.. _igrf-validation-history:

IGRF validation development record
==================================

This is the chronological laboratory record, including rejected models,
representations and numerical controls. References to "current" or
"latest" below describe the experiment at that point in the record, not
today's acceptance status. Start with :ref:`igrf-validation` for the
selected equations, current evidence and unresolved checks. Retaining
an experiment here does not keep it as a supported solver option.

The later interface-transmission laboratory record, frozen through
2026-10-28, and the overview snapshots through 2026-11-04 are indexed in
:ref:`igrf-validation-controls`. The active file and
artifact map is :ref:`igrf-validation-implementation`; neither history
page is the current reproduction workflow.

.. _igrf-steady-record-2026-11-12:

Steady refinement and observer audit, 2026-11-12
------------------------------------------------

The following overview and implementation status were moved verbatim
out of the current entry points while the corrected upper-space ribbon
checks were running. Statements about pending work belong to this
dated record. No arrays, source snapshots or validation results were
deleted or relabelled. Start with :ref:`igrf-validation` for current
acceptance and :ref:`igrf-validation-implementation` for active roles.

Recorded overview
~~~~~~~~~~~~~~~~~

Current evidence and next decision
----------------------------------

The continued solve and its targeted independent ribbon/current checks
are complete. The largest of four tested cap arcs remains
``2.03393 mV`` while its last solve correction is only ``0.00032 mV``.
The interface-space omission below is repaired, but it is not the
whole cause. Further linear iterations or Green-source quadrature are
not the remedy for this measured plateau. The remaining coupled
potential/current representation has not yet been shown convergent.

The new fixed-state numerical controls separate two further limits:

* Tightening the adaptive upper sheet/potential quadrature by 1,000
  changes the two critical cap voltages by less than ``2e-13 V``.
  This tests the adaptive tolerance, which is not changed by raising
  the ordinary source order. Evidence:
  ``interface-upper-adaptive-control-20261112.json``.
* Refining the lower source inverse from ``192:64:256:8`` to
  ``256:80:384:8`` changes the scaled physical-work vector by
  ``1.99e-11`` relative to the drive, holding the upper form fixed.
  Applying the coupled preconditioner to that difference changes the
  two critical ribbons by ``0.0000793/0.000000409 mV``. This is an
  independently observed sensitivity correction, not a converged
  fine-rule trajectory or a rigorous error bound. Lower power changes
  by ``5.72e-11`` relative. Evidence:
  ``interface-m20-fine-inverse-audit-20261112.json`` and
  ``interface-lower-inverse-sensitivity-20261112.json``.

The next coupled upper extension initially exposed a coordinate
construction problem. Factoring transformed old fields together with
new raw harmonics magnified intermediate cancellation; the declared
gradient-reconstruction test failed at ``2.02e-6``. Factoring the raw
physical basis first, rotating its orthonormal image, and solving back
to raw coordinates gives ``2.43e-8`` with the **same complete span**.
Old columns are retained exactly; there is no SVD cutoff, mode removal
or relaxed tolerance. A manufactured overlapping-space regression
fails with the previous construction and passes with the replacement.
Evidence: ``upper-coordinate-conditioning-20261112.json`` and
``upper-coordinate-raw-qr-20261112.json``.

``upper_refinement.py --preconditioner`` now continues the corrected
state and its independently evaluated residual. It never restarts from
the approximate preconditioner's equilibrium. The SH24/order20 to
SH32/order24 extension retains all current/sheet/lower coordinates and
keeps the upper interface radial order at 10. Preparation is complete
under ``upper-joint-stable-continuation-20261112``; its output is only
a coupled seed until complete physical-work corrections have finished.
The independent seed probes in ``upper-joint-seed-ribbons-20261112``
change the critical cap ribbon from ``2.03393`` to ``1.87695 mV``;
another changes from ``1.45569`` to ``1.49383 mV``. Thus this enlargement
alone has not removed the discrepancy. Its algebraic correction residual
is ``1.67e-9``, with an ill-conditioning warning: physical work and
fields, not that residual alone, decide whether the seed is usable.

A separate observer audit found that several energy, weak-work and
dynamic path integrations split the native spline intervals but omitted
the locally inserted closed-region knots. They now split at those knots
as well. A manufactured C2 scalar has an analytic degree-one moment;
the same low-order rule changes from an error of ``1.49e-6`` to the
declared ``2e-10`` relative tolerance. No physical mode, singularity or
integration region is removed. The current steady source-work solve
already included these knots, so this fix does **not** explain away its
ribbon plateau. Historical observer results remain historical; corrected
observers must be run on the eventual accepted trajectory.

Potential-energy reuse now checks the particular boundary's unchanged
scalar trial and tied sources, rather than rejecting an unchanged lower
form solely because the upper free basis changed (or conversely).
Geometry and original evidence checks remain mandatory. Neither current
energy nor an older trajectory's acceptance is transferred by this reuse.
The closed-log tied-potential switch is part of that identity: equal FAC
arrays with a changed switch do not define the same scalar magnetic field.
A regression reproduces and rejects that previously unchecked change.

Two additional controls do not support further ad hoc numerical changes.
``chart-metric-conditioning-20261112.json`` compares the tangent-Gram
determinant with the squared cross-product area in both regions, both
legs and three heights. Their relative difference is below ``9e-16``;
the smallest normalized area squared is 0.758 on these probes, including
chart distances down to ``1e-10``. This is a metric-conditioning check,
not validation of the geometry fit itself. Replacing the cap-current
pole envelope by a common linear envelope also gives no consistent
projection improvement at matched degrees, so the basis is unchanged
(``cap-pole-envelope-comparison-20261112.json``).

The final-state omitted-test check is complete on the finer
``64:192:32`` upper rule. Retained SH/regional moments are at most
``3.77e-12/1.63e-12``; omitted SH25--32, radial and longitude21--24
moments reach ``1.80e-8``, ``1.60e-9`` and ``6.58e-9`` respectively.
Their independent-gradient controls are ``1.29e-10``, ``9.05e-11``
and ``1.07e-12``. This confirms omitted physical test directions on
the final corrected state, independently of the earlier iteration.
These are normalized individual moments, not ribbon-error bounds.
Report: ``interface-final-upper-tests-20261112.json``.

**Located approximation restriction:** the bounded cap FAC space had
reached longitude order 20, but the independently variable grazing
residue and both separating sheets still stopped at order 12. For
``t=sin(a)``, a bounded enrichment
``[P_p(2t-1)-(-1)^p]/t`` has zero limiting ``t*alpha``. Neither more
free-potential coordinates nor these bounded current columns add a
missing residue Fourier mode. Bounded polynomials could still approximate
its field away from the interface with increasing radial resolution;
that is not an economical representation of the known asymptotic shape.

``steady_reference_current_spectrum.py`` measures the independent
voltage solution's required currents. It takes the divergence of the
physical upper current, divides by the conserved unit-FAC flux, and
only then Fourier analyzes it. Thus geometry harmonics are not mistaken
for current-coordinate harmonics. The lower co-normal current jump
similarly measures each sheet. Decreasing chart distance from 0.02 to
0.005 and halving the derivative step gives stable nonzero tails.
At 0.005, the grazing-residue tails above order 12 are 0.620% and
0.551% RMS for the two legs; the sheet tails are 0.0918% and 0.0878%.
These are limiting-trace diagnostics, not ribbon-error percentages or
a claim that the independent voltage solution is exact. Report:
``steady-reference-current-spectrum-reproducible-20261111.json``.
The polynomial-geometry references at Fourier orders 36 and 48 give
the same tails to about eight significant digits; constraining the
grazing geometry changes them by less than 0.02% relative. Reports:
``steady-current-spectrum-polynomial-m36-20261112.json`` and
``steady-current-spectrum-polynomial-m48-20261112.json``. This controls
reference Fourier bandwidth and geometry evaluation, not its radial
approximation error.

``interface_current_refinement.py`` adds the missing residue and sheet
modes together through order 20: **64 coordinates**, retaining all
14,059 old unknowns and their fields. The residue uses the existing
``(1-t*t)/t`` carrier; a bounded constant-alpha contribution enforces
only the original global current-balance constraint. Lower weighted
transmission potentials and the full upper cusp follow the same modes.
The source, adjoint-work, Green-field and potential-energy evaluators
now use the carrier's actual Fourier width, not a hidden order-12 cap.
No field is smoothed, regularized or fitted to a measured residual.

The coupled assembly and two complete-work corrections are finished:
``interface-m20-corrected-20261111.npz``. The work residual falls from
``7.73e-9`` to ``1.50e-9`` relative to the drive. An independent direct
Green evaluation of the previously worst cap arc gives ribbon defects
``2.05715`` mV before enrichment, then ``1.73300``, ``1.67264`` and
``1.65391`` mV through the saved correction iterates. Thus the missing
trace family explains part, **not all**, of the discrepancy. The last
work correction changes that observable by ``0.01873`` mV; a small
work norm must not be substituted for an observable solve-error check.
Raising the Green-source quadrature from 32 to 48 changes the final
defect by only ``2.28e-11 V``. Against the independent steady voltage,
the upper/lower endpoint biases are approximately ``+1.341/-0.313 mV``.
Thus source quadrature is not the limitation on this arc; most of its
remaining mismatch is at the upper endpoint. Report, source hashes and
executed commands: ``interface-peak-controls-20261112.json``.
The full fixed-path and current comparisons are complete on this saved
state. Across the declared paths, maximum absolute lower loops,
upper loops and closed ribbons change from ``0.152/0.531/0.507 mV``
to ``0.0859/0.107/0.248 mV``. The worst cap ribbon changes only from
``2.057`` to ``2.041 mV``. All checked patch-current balances, including
crossing patches with their line sheets, are below ``1.63e-9`` on
their normalized scale. This continuity check is not agreement with
the independently solved current: the resolved cap patches still
differ from that reference by about ``0.073--0.099 A``. Reports:
``interface-m20-physical-paths-fixed-20261112.json`` and
``interface-m20-current-reference-20261112.json``. The queued power
check on this superseded state was stopped; energy must be checked on
the continued solution. Old energy and dynamic results do not validate it.
The completed cap pair at longitude 0.7 prevents a uniform
improvement claim: the corresponding arc on leg0 worsens from
``1.78204`` to ``2.04055 mV``. Meanwhile its upper loop decreases in
magnitude from ``0.21827`` to ``0.00234 mV``, and leg1's upper loop
decreases from ``0.45207`` to ``0.04096 mV``. Upper surface Faraday and
field-line endpoint mapping are distinct requirements; improving the
first has not removed the second's roughly 2 mV discrepancy.
In the curl-free limit, write ``E_I=-grad(Phi_I)`` and
``E_M=-grad(Phi_M)``. On one cap define the mapped scalar difference
``DeltaPhi=Phi_M-Phi_I``. A ribbon defect is then
``-[DeltaPhi(q2)-DeltaPhi(q1)]``, not a surface-curl measurement.
Transported-current tests constrain moments of this scalar difference;
free magnetic-potential tests constrain the separate surface curls.
At finite resolution neither family replaces the other. This is why
the next representation comparison must also check omitted bounded-cap
current tests, rather than assuming that finer upper potentials alone
will remove the mapping error. The rotational parts must still be
measured before applying this curl-free attribution quantitatively.

The first completed closed-field paths expose a larger solve
uncertainty than that cap arc: at longitude 0.7, one closed ribbon
changes by ``0.18853 mV`` between work corrections 1 and 2. Its final
current-balance errors are below ``1.8e-10 A``. Do not interpret that
ribbon change as spatial convergence. ``interface_work_checkpoint.py``
exports the verified border and final work into the existing
``steady_work_refinement.py`` workflow; four further physical-work
corrections are complete without reassembling or changing the space.
The saved state is ``interface-m20-work-continued-20261112.npz``
(SHA256 ``ba281bc83006935d2c3657bca7cadccb9e43f9da0e93256478c4b585060ad6af``).
Its re-evaluated work residual is ``3.08e-11`` relative to the drive.
The same closed ribbon changes from ``+0.06545 mV`` to ``-0.01310``
and ``-0.03813 mV`` in the first two additional corrections. Thus a
small work norm still does not certify this observable's solve error.
The export regression checks both lower Hall directions, unchanged
old blocks, forcing and the exact carried state. No old-state energy
result will be attributed to the continued solution.

The paired direct cap probe already separates these errors. Through
the first two additional work corrections, the leg0 defect changes
``2.04055 -> 2.03543 -> 2.03286 mV``; leg1 changes
``1.65391 -> 1.66200 -> 1.66471 mV``. The continuing solve is
therefore not removing the cap plateau. Report:
``interface-continued-ribbons-step2-20261112.json``. Batching both
endpoints reproduces the earlier separately evaluated electric and
current fields to ``6.3e-16`` relative on this control. The path driver
now shares their source preparation and still checkpoints each leg
separately; the solve's numerical code is unchanged.

The final cap probes confirm the plateau: at longitude 0.7 the two
critical defects are ``2.03393`` and ``1.66348 mV``. The last work
correction changes them by only ``0.00032`` and ``-0.00028 mV``.
On leg0 the independent scalar reference attributes the defect to
upper/lower biases ``+1.68968/-0.34425 mV``. At longitude 4.6 the
corresponding cap defects are ``1.45569`` and ``1.83882 mV``.
These are four fixed arcs, not a new full-path maximum. The measured
closed arc at longitude 0.7 settles to ``-0.02691 mV``, with a last
correction of ``0.00275 mV``. Further linear-solve iterations are not
a remedy for the cap discrepancy. The previously worst closed arc at
longitude 4.6 remains ``0.25056 mV``, with a last correction of only
``-0.00010 mV``. Report: ``interface-continued-ribbons-step4-20261112.json``.
All probes use the hash-identified step4 state; batching agrees with
the earlier unbatched control to ``3.4e-15`` relative or better.
Independent currents on the same
continued state are in ``interface-m20-continued-current-reference-20261112.json``;
resolved-patch RMS differences from the independent reference are
``0.02097 A`` closed and ``0.09057 A`` cap. The maximum change from
the first enlarged state's resolved patch currents is ``0.000724 A``.

A separate projection diagnostic asks whether the cap FAC span itself
can describe the independent steady reference. It compares the regular
numerator ``t*alpha`` in ``dt dv`` measure, retaining the actual
``cos(a)**m`` pole envelope. With the existing degree12/order20 span,
the best sampled relative errors are approximately ``9.11e-5`` and
``2.33e-5`` for the two legs, versus ``1.02e-3`` and ``2.66e-4`` for
the solved current. Split-knot Gauss orders8/12 and derivative steps
``1e-5/5e-6`` preserve this factor-of-eleven separation. QR is used
only for this observer projection; no fitted current enters a solve.
These coordinate-L2 errors are not ribbon, physical-energy or total
current-error bounds. Nor do they prove that the upper potential alone
is responsible. They argue against a diagnosis based only on the
number of cap current polynomials: the coupled solution is appreciably
farther from the reference than this component's available span requires.
Reports and executable source are retained in
``reference-cap-envelope-space-split-q8-h1e-05-20261112.json`` and
``reference-cap-envelope-space-split-q12-h5e-06-20261112.json``. The
preliminary unenveloped observer is explicitly marked invalid; it
was never used by the model.

``upper_faraday_tests.py`` separates retained from omitted upper
potential tests, using the physical load and an independent gradient
as a zero-work quadrature control. Retained SH/regional moments are
at about ``5e-12`` or below, but omitted SH25--32 and longitude21--24
moments remain nonzero. On the initial enlarged state their
maximum dissipation-normalized values are ``2.43e-8`` and ``1.14e-8``;
the corresponding gradient controls are ``1.29e-10`` and ``1.07e-12``.
Added radial tests give ``1.96e-9`` versus a ``9.05e-11`` control.
Restricting the omitted-longitude test to the already retained radial
and logarithmic families still gives ``9.42e-9``: its signal does not
depend on increasing radial and angular orders simultaneously.
These moments identify remaining upper representation error; they
are neither ribbon-error bounds nor observations of the final iterate.
Report: ``upper-faraday-outside-space-20261112.json``. The next upper
space test must retain the new current traces and re-solve the coupled
equations, not correct the upper electric field after the solve.

The direct lower point observer also retained a fixed order-12 lifting
layout. It now derives that layout from the actual carrier, as the work
and Green-source routines do. A new regression reproduced the failure
at order16 before the fix. This observer bug did not enter the solved
work operator or explain the old order-12 discrepancy. The pre-fix
assembly sources are preserved in
``interface-assembly-sources-20261112.tar.gz``; no solve was discarded.
The source, work, transmission, Green-field and potential-energy
regressions, including checkpoint continuation and completeness of the
matched cap/interface span, pass: **314 tests**, recorded in
``interface-current-batched-regression-20261112.xml``. The complete
current span has only its single total-current constraint, not a
missing low-radial-degree block at the newly admitted longitudes.

**Completed fixed-space comparison:** compare the corrected magnetic state with
the independently solved steady voltage on both boundaries, retaining
the separating-sheet line measures. Do not infer full-space accuracy
from a small algebraic residual or from moments in the trial space.
The comparison below keeps physical trial resolution fixed; it motivates
the targeted trace extension above rather than another general refinement.

Let the boundary loads be ``K`` below and ``g`` above. For a voltage
``Phi`` constant along each connected field line, ``E=-grad(Phi)``.
Integration by parts gives

.. math::

   \int_I K_v\cdot E_I\,dS=-\langle j_{r,v},\Phi_I\rangle,
   \qquad
   \int_M g_v\cdot E_M\,dS=+\langle j_{r,v},\Phi_M\rangle.

The brackets include the sheet's line measure, not only smooth FAC.
The two contributions cancel for every admissible transported-current
test; closed-line contributions cancel between hemispheres. This
identity does not require either numerical equilibrium solver. Free
potential-test loads have zero surface divergence and zero work against
this gradient. It is therefore a direct compatibility check, not a
comparison of two sides produced by the same evolution matrix.
It holds even for a voltage that does not solve current continuity:
the reference's current balance therefore needs its separate checks.

``steady_reference_comparison.py`` computes these source integrals
separately from work against the reconstructed boundary fields. It
now uses **tangential E directly**, with the full forward Hall and
Pedersen laws retained. The surface gradient comes from scalar
derivatives and the surface metric; no division by ``B0.n`` is needed
for either work or path voltages. Its squared field-error diagnostic
is an ordinary tangential electric L2 norm, not a magnetic-energy or
inverse-load norm. No fitted field replaces a physical solution.

The comparison has isolated the following effects on the exact
corrected state cited below. Physical trial resolution is unchanged.

* **Lower source/reconstruction compatibility:** directly integrated
  source work and reconstructed field work agree to ``5.12e-11``
  relative; increasing Gauss order 8 to 12 gives ``5.64e-11``.
  These are norms of work vectors in saved coordinates, not bounds on
  all fields. Both sheet line measures are included; closed-line
  endpoint contributions cancel independently. The negative-control
  regression test deliberately omits a sheet and fails the identity.
  Lower self-work and directly integrated dissipation agree to
  ``2.97e-15`` relative. Reports: ``steady-reference-lower-20261111``,
  ``steady-reference-lower-work-control-20261111`` and
  ``steady-reference-lower-audit-20261111``.

* **Upper diagnostic quadrature:** the new angle-split rule initially
  produces a reference compatibility defect dominated by free
  potential tests. Their exact work is zero on the complete sphere.
  Testing this without any FAC Green integral gives work-vector norms
  ``3.17e-8``, ``2.35e-9`` and ``4.98e-10`` at Gauss orders 4, 8 and 12.
  The already-used endpoint-mu rule gives ``1.54e-13`` and ``3.48e-14``
  at orders 48 and 64. Thus the large potential-test defect was
  **under-integration in the new diagnostic**, not a demonstrated
  formulation error. These absolute work-vector norms depend on test
  normalization. ``steady_reference_potential_work.py`` records the
  independent identity. The complete upper comparison now uses the
  endpoint-mu rule, retaining every current and sheet column.

* **Complete upper check, now finished:** with endpoint-mu rule
  ``64:128:32``, upper reference work plus the independently integrated
  lower source work has relative work-vector defect ``8.64e-9``.
  Adding the independently reconstructed lower work gives ``8.65e-9``.
  The absolute defects separate into ``3.48e-14`` for upper potentials,
  ``1.47e-14`` for the original current/sheet block and ``2.89e-14``
  for bounded cap currents. The latter is about ``5.64e-9`` relative
  to its source-work norm, rather than the coarse observer's ``3.3e-5``.
  Actual upper work at the saved magnetic state changes only
  ``3.56e-11`` relative to the upper drive when the rule changes from
  48 to 64. This checks both reference compatibility and the actual
  assembly, not merely power in one state direction. Report:
  ``steady-reference-upper-adapted-20261111.json/.npz``.
  Its tangential electric RMS discrepancies are ``2.87e-5`` and
  ``2.00e-5`` relative on the two upper caps. Those finite-rule field
  norms are not bounds on individual ribbon errors or current derivatives.

* **A global inverse-load norm is not justified for the polynomial
  reference.** Its closed equatorial chart misses the exact tangency
  curve by about **4.23 m** at one diagnosed longitude. An artificial
  interior root of ``B0.n`` occurs at chart angle ``1.0314e-6`` while
  ``B0.E_t`` is nonzero there. Reconstructing ``E_n`` by ideality
  therefore creates a pole. Positive-form arithmetic reproduces the
  growth under quadrature refinement, ruling out cancellation alone.
  The existing exact-tangency geometry control removes that local
  incompatibility, but is **not** substituted into the saved volume
  geometry or magnetic solution. The abandoned global-fit prototype
  was removed without running it. Earlier finite-rule inverse-load
  norms must not be cited as global accuracy. This equatorial artifact
  is distinct from the closed/cap separating footprint and does not
  explain away the finite ribbon error. Reproduction:
  ``steady_reference_grazing.py`` and
  ``steady-reference-grazing-compatibility-20261111.json``.

The independent scalar voltage also localizes the path error without
any inverse load or global norm. For the largest checked cap ribbon,
the reference arc voltage is about ``-15.56913 V`` at both ends:

.. list-table:: Signed endpoint bias against independent voltage
   :header-rows: 1

   * - Endpoint
     - Corrected magnetic-state bias
   * - Lower ionosphere
     - ``-0.390862 mV``
   * - Upper boundary
     - ``+1.666285 mV``
   * - Upper minus lower
     - ``+2.057146 mV``

Increasing the reference Fourier order from 36 to 48 changes the
individual endpoint attribution by ``0.000287 mV`` on this arc.
The two biases necessarily subtract to the measured ribbon error;
their agreement is a localization, not a second independent success.
The arc integrations of the reference match exact corner voltage
differences to about ``1e-11 mV``. The largest separate crossing-loop
quadrature error is ``0.000529 mV``. On the largest closed ribbon the
two lower-end biases are ``-0.401721`` and ``+0.105135 mV``. Reports:
``steady-reference-paths-20261111.json`` and its tangential-only
re-evaluation ``steady-reference-tangential-paths-20261111.json``.

The two references keep the **radial partition fixed**. Their Fourier
agreement is not a complete reference uncertainty budget. In the
near-grazing cap patch with angles ``[0.02, 0.06]`` at longitude 2.7,
the reference's opposite endpoint outflows are approximately
``+1.0384e-7`` and ``-9.7173e-8`` in audit units. Their mismatch is
``6.67e-9``: only ``1.20e-4`` relative to the full unsigned perimeter
flux, but about **6.4% of either small net endpoint flow**. The
six-patch junction diagnostic reaches ``3.02e-4`` relative to the sum
of absolute co-normal currents at finite angular offset 0.005.
These checks include both boundaries and all junction regions; they
are not exact interface limits. Neither normalization may be presented
as a uniform current error. The finite ribbon mismatch is independent
of this reference uncertainty, while its precise endpoint attribution
still requires reference radial/geometry controls.

A **matched** geometry control is now re-solved with the same current
voltage basis, 32 intervals, Fourier order 36, and quadrature 24:224.
Exact tangency changes the main cap arc's reference voltage by only
``0.0000256 mV``; it cannot account for the ``2.057 mV`` ribbon
mismatch. The selected closed arc changes by ``0.005917 mV``, versus
its ``0.507 mV`` mismatch. The cap finite-current and junction errors
are almost unchanged; correcting the grazing geometry does not certify
the voltage reference either. Its largest sampled closed-patch
normalized current defect increases to ``4.68e-5``. Report:
``steady-reference-voltage-constrained-k32-m36-q24-20261111.json``.
This is a boundary-reference sensitivity check, **not** a modification
of the saved magnetic geometry or an independent dynamic solution.
Older constrained-voltage coefficients used a different cap basis;
their matching array sizes do not make them usable in today's evaluator.

**Interpretation:** lower source inversion is not the demonstrated
limiter of these errors, and a diagnostic quadrature failure must not
be reclassified as a physical defect. The residual remains real on
finite paths, with the upper endpoint dominating the checked cap
ribbon. The complete upper/source compatibility check now also passes
to the measured numerical accuracy. This supports a **coupled-space
limitation**, rather than a missing transported-current or interface
term in the tested steady identities. It does not yet distinguish
which upper/current/potential directions or poorly conditioned
combinations limit the ribbon. The independent reference retains its
own finite current errors. There is no new evidence here requiring
a different boundary law, but there is also no proof of full formulation validity or dynamic
energy acceptance. Do not start another all-space refinement on the
basis of the discarded global norm.

The focused comparison, source-work and steady-voltage suite passes
**78 tests**, including a missing-sheet negative control, tangential
work at grazing and rejection of incompatible saved coefficient bases.
Record: ``steady-reference-regression-20261111.xml``. These tests do
not replace the physical accuracy and dynamic gates above.

The eight-case corrected states and independent checks are complete:
closed-current degrees
15/19, longitude orders 28/32, and lower-potential knot counts 29/33.
All retained currents, sheets and both potentials respond. Following
three physical-work corrections, boundary, current and ribbon checks
use those exact states. Three further corrections of the finest state
reduce its complete-work residual to ``1.36e-11`` without changing
resolution. Neither result establishes full physical acceptance.

This is a **targeted closed-space study**, not full simultaneous
refinement: potential Fourier order, cap and upper spaces stay fixed.
No dynamic trajectory or magnetic-energy matrix is inherited.
The detailed earlier results, including worsening controls, are
preserved in :ref:`igrf-steady-record-2026-11-11`.

**New localization:** independent, unprojected electric-field integrals
find essentially zero smooth potential-test moments at longitude orders
31--32, but moments near **1 mV** at orders 33--34. The potential trial
stops at order 32. Three current-source inverses reproduce this jump
within a few ``1e-9 mV``. Further work correction reduces retained
moments without removing the omitted band. This identifies a concrete
finite-space limitation, not an integration error that more quadrature
alone can remove.

The completed pilot added 32 admissible lower-potential functions:
orders 33--36 with two smooth radial polynomials on each closed leg.
Their values and gradients vanish at chart ends. FACs, sheets, geometry,
loads and interface conditions were unchanged, and all old amplitudes
remained free. This was **targeted Galerkin enrichment**, not complete
Fourier refinement. Its independent physical observations below show
partial improvement, not acceptance based on its own matrix.

The first coupled seed confirms the specific missing-band mechanism.
With unprojected E and the same smooth tests, the maximum at orders
33--36 falls from **1.04706 mV** to **6.5e-9 mV**. Current inverses
192 and 256 agree within **6.8e-9 mV**. The still omitted 37--40 band
increases from **0.20145 to 0.27005 mV**, so eliminating the added
moments is not global convergence. Retained 31--32 moments remain below
**1.6e-6 mV** in this seed. Reports:
``potential-band-before-20261111.json`` and
``potential-band-seed-20261111.json``.
The complete physical-work audit of the seed is ``2.91e-10``;
two further corrections are complete, with final residual ``2.58e-11``.
The saved state is ``potential-band-m36-l1-corrected-20261111.npz``
(SHA256 ``1596ddcb741c89328c5e415df918348b5c69803ad8a2b587bc8825e3eb7926d8``).
Independent loop/ribbon, current and steady-power comparisons use this
exact state, retaining all correction iterates to measure solve
uncertainty. The full path and power reports are complete.
These iterates are not time samples.
No trajectory or magnetic-energy acceptance follows.

The final corrected-state moments retain the same pattern: orders
33--36 are below ``6.8e-9 mV``, while the omitted 37--40 band reaches
**0.27205 mV**. At a fixed current inverse, increasing native/current
work Gauss orders from 8/4 to 12/8 changes these moments by only
``7.4e-12 mV``. This separates electric-work quadrature from the
current inverse and finite test space. Reports:
``potential-band-corrected-moments-20261111.json`` and
``potential-band-moment-quadrature-20261111.json``.

Independent currents on the same wider patches change only slightly:
closed RMS error **0.03284 to 0.03257 A** (about 1.40% of the reference
RMS), cap RMS error **0.09115 to 0.09114 A** (about 0.438%). The narrow
near-interface closed test remains **0.3363 A** versus **2.4150 A**
reference RMS. These are not zero or within reference uncertainty.
Reports: ``potential-band-before-current-reference-20261111.json``
and ``potential-band-current-reference-20261111.json``. The targeted
potential enrichment is therefore not a complete current-closure fix.

Broader radial tests confirm the enrichment's limited span. At the same
longitude orders 33--36, the two added radial polynomials have negligible
moments, but unadded radial degrees 2--5 retain maxima of
0.215, 0.422, 0.396 and **0.579 mV**. Retained longitude orders 31--32
remain below ``1.8e-8 mV`` through all six radial tests. These use
native/current work Gauss orders 16/12 and the fixed 256:64:256:8
source inverse. Thus the pilot has not completed the missing Fourier
band; more quadrature cannot supply its missing radial directions.
Reports: ``potential-band-before-radial-tests-20261111.json`` and
``potential-band-after-radial-tests-20261111.json``.
Increasing the diagnostic Fourier order from 64 to 80 and longitude
quadrature from 256 to 384 changes these moments by at most
``1.48e-8 mV``. The 0.579 mV moment is not explained by a fixed angular
source-inverse cutoff. This is an observer control on the same state,
not a refined model solve:
``potential-band-angular-observer-control-20261111.json``.

The completed independent closed paths show a genuine but incomplete
improvement. The maximum lower-loop defect decreases from **0.51687
to 0.36855 mV**, and the maximum closed-ribbon defect from **0.53920
to 0.48216 mV**. Not every ribbon improves: one changes from
**0.00050 to 0.05432 mV**. The last work correction still changes one
ribbon by 0.00627 mV, so solve uncertainty must remain visible even
with a tiny scaled work residual. These are direct Green-field path
integrals, not fitted electric potentials or normalized test moments.
The partial readout ``potential-band-closed-paths-20261111.json``
is now supplemented by the complete
``potential-band-physical-paths-20261111.json``. Cap-ribbon maxima
change only from **2.05136 to 2.04885 mV**, while upper loops worsen
slightly from **0.50716 to 0.51971 mV**. Separator-crossing lower
loops improve from **0.05444 to 0.04207 mV**. Current continuity
remains accurate: maximum defects are ``3.11e-10 A`` closed,
``2.66e-10 A`` cap and ``2.34e-6 A`` across the separator (maximum
normalized defect ``1.62e-9``). The crossing check includes the sheet's
line measure; it is not a fictitious interhemispheric ribbon.
For scale, the largest closed-ribbon defect compares endpoint voltages
0.305324 and 0.304842 V: approximately 0.16% of either voltage.
The maximum reported RMS-path-normalized closed-ribbon defect is
``8.92e-5`` (0.00892%). These are different normalizations, neither
of which replaces the absolute error or the current-reference checks.

Independent power integration on this exact state gives relative
imbalances ``-6.34e-12`` and ``-4.42e-12`` at upper integration orders
48 and 64, respectively. Lower work uses ``256:64:256:8``; the total
current is paired with the total electric field, retaining cross terms.
This is **steady boundary power** with an analytically zero energy
rate, not a reconstructed volume-energy or dynamic validation.
Report: ``potential-band-steady-power-20261111.json``.

The completed assembly, ``potential-full-band-m36-20261111``,
extends orders 33--36 on all existing radial and interface functions:
1,152 additional potential coordinates instead of the pilot's 32.
This is about an 8.9% increase in the full state, not an increased
polynomial order or narrower artificial sheet. FACs, loads and all
old fields are retained. Work is checkpointed one Fourier order at
a time; these batches are not separate physical solves. The initial
checkpoint retains the exact old solution embedding, then
``potential_band_audit.py`` and ``steady_work_refinement.py`` supply
the coupled correction and physical-work checks. Assembly took 2,962 s;
the new forward/reverse block mismatch is ``2.54e-16`` relative and
the complete symmetric work form passes Cholesky. These are assembly
checks, not field accuracy. The coupled seed's complete physical-work
audit is ``4.44e-10`` relative to the drive, completed in 941 s.
Three work corrections are complete; the final complete-work residual
is ``9.44e-12`` relative to the drive. The corrected state is
``potential-full-band-m36-corrected-20261111.npz`` (SHA256
``8decc5fc4080eb02ae117a4b0e23cb55312625a28c6400e580174fefc3874f61``).
Its independent current, potential-moment, physical-path and steady
boundary-power checks are complete. From the prior corrected state
to this one, maximum lower-loop error changes ``0.516875 -> 0.152445 mV``,
upper-loop error ``0.507155 -> 0.531457 mV``, closed-ribbon error
``0.539199 -> 0.506856 mV`` and cap-ribbon error
``2.051364 -> 2.057146 mV``. Not all checks improve. Independent steady
power gives relative defects ``-6.34e-12`` and ``-4.42e-12`` at upper
quadrature orders 48 and 64, with identical source order 32. This is
boundary power at analytically zero energy rate, **not volume-energy
or dynamic acceptance**. Reports: ``potential-full-band-physical-paths-20261111``
and ``potential-full-band-steady-power-20261111``.
The inherited near-singular coordinate
warning remains (estimated reciprocal condition ``1.35e-16``); no
directions are truncated. Physical re-evaluations and observable changes,
not the small algebraic residual alone, must establish solve accuracy.
The observed improvement in some lower tests is not full convergence.

The first uncorrected full-band seed has independent observations,
not yet complete-work or trajectory acceptance. Its tested orders
33--36, including radial degrees 0--5, are below ``2.94e-9 mV``;
orders 31--32 still reach ``3.09e-6 mV`` before work correction.
The omitted 37--40 band reaches **0.31060 mV**, larger than the pilot's
0.27205 mV. Thus the error has not disappeared merely because the
newly enforced moments vanish.

To compare the same 240 nonorthogonal tests fairly, form their physical
Gram matrix ``G_ij=integral K_i.K_j`` and work vector
``r_i=integral K_i.E``. The restricted dual norm
``sqrt(r.T G^-1 r)`` decreases **4.3270 -> 3.0551 -> 1.3600 mV**
for the old state, pilot and full-band seed. This quantity is invariant
to test rescaling; it is neither a loop voltage nor a global error
bound. Independent Gram quadratures differ by ``7.11e-15`` relative.
The initial seed observation uses current inverse 192:64:256:8;
the two earlier observations use 256:64:256:8. Refining the seed-source
inverse to 256:80:384:8 changes the moments by at most ``1.09e-8 mV``
and the restricted norm by ``5.51e-9 mV``. This is far below the
remaining 0.31060 mV omitted-band residual. The final corrected-state
comparisons remain separate checks.
Reports: ``potential-full-band-seed-moments-20261111.json`` and
``potential-fixed-test-norm-20261111.json``, with the finer observer in
``potential-full-band-seed-source-control-20261111.json``.

The seed's independent wider-patch current RMS errors are **0.03163 A**
closed and **0.09113 A** cap: only a modest improvement over the old
0.03284/0.09115 A. Near-interface closed error remains 0.33605 A.
Report: ``potential-full-band-seed-current-reference-20261111.json``.
This does not justify assuming that a larger current degree alone is
the cure. Earlier fits to independent interior cell currents already
demonstrated substantially better approximation capacity than the
coupled solution selected; they did not establish global potential,
cap or interface adequacy. The remaining question is the accuracy and
stability of those **coupled** spaces, not just the number of unknowns.
The fits and their worsening high-degree control remain in the
historical record; no fitted field is inserted into a physical state.

An interface-domain review also tested whether shared free-potential
slopes impose an extra, unphysical condition. They do not in the
stated non-grazing, smooth-load footprint setting. Let ``t`` be the
footprint tangent and ``m=t cross n``. Current continuity fixes the
normal sheet-current jump ``[K.m]=sigma``. Distributional Faraday
requires ``[E.t]=0``, so the tangential jump is

.. math::

   [K\cdot t]=\beta=-\frac{R_{tm}}{R_{tt}}\sigma.

The existing tied potential cusp supplies this jump. An additional
normal-slope jump ``gamma`` in the continuous free scalar would add
``R_tt*gamma`` to the tangential electric jump. Here
``R_tt=etaP*(1-(b.t)^2)>0`` away from lower grazing. Thus the
**remainder** must have matching slopes; the full potential is not
assumed C1. An electric jump normal to the footprint remains allowed.
The new distributional manufactured test checks this distinction,
alongside the existing actual-tensor transmission test. This rules out
one proposed source of overconstraint; it is not a reconstruction
theorem at grazing points or proof of the complete model.
On 512 independent points of the saved IGRF footprints, ``R_tt`` lies
between **0.1334 and 0.1616 ohm**, with minimum ``abs(b.n)=0.7313``.
The actual lifting satisfies ``R_tm+R_tt*beta/sigma=0`` within
``6.94e-17 ohm``. Thus the nondegeneracy assumption applies to these
footprints, not merely a flat illustrative example. Report:
``interface-slope-domain-20261111.json``.
The interface, source-solve and interface-potential regression suite
passes **188 tests**, recorded in
``potential-interface-domain-regression-final-20261111.xml``.

A separate regression exposed cancellation in the experimental upper
load at nearly grazing incidence. Writing its tangential part as
``abs(c)*g + w*(w.g)/(1+abs(c))``, with ``w=n cross b``, preserves
the small positive impedance without subtracting nearly equal values.
This is the same boundary law, already used in the production
impedance operator, not a load floor or regularization. It does not
explain the observed millivolt-scale closed-boundary discrepancies.

Identified states and observations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **Previous corrected state:** ``balanced-fine-iteration4-20261111.npz``,
  SHA256 ``1373ca30e3ae6fe20950ca1cbb628ab8910a059a3bae5ce7c8be7aa360d597b7``.
  Complete physical-work residual: ``4.76e-11`` relative to the drive.
  Independent Green maxima: lower loop **0.41749 mV**, closed ribbon
  **1.05200 mV**, cap ribbon **2.09649 mV**. The independent steady
  power imbalance is ``-3.51e-12`` relative. Small work and power
  residuals therefore do **not** establish Faraday consistency.
* **Enlarged initial state:** ``joint-p19-m32-work-20261111.npz``,
  SHA256 ``920c039efdfe681cc2fdbd40f79ae2e9345ed5cafe3555e4f6450b8ddf24b108``.
  Adding 388 closed-current directions gives an algebraic residual
  ``4.97e-15``, but the independent physical-work audit gives
  ``7.00e-8``. Its physical-work correction is still needed. It is
  not the final state of the eight-case study.

The following initial observations are retained for comparison; they
are superseded as solution states by the completed work corrections:

.. list-table:: Same scalar observer and four fixed closed arcs
   :header-rows: 1

   * - Quantity
     - Previous corrected state
     - Enlarged initial state
   * - Flux-weighted scalar mapping RMS (mV)
     - 0.17955
     - 0.09216
   * - Largest absolute defect on the four arcs (mV)
     - 1.05200
     - 0.50599
   * - Signed defect on the fourth arc (mV)
     - +0.14144
     - -0.50599

The maximum decreases, but not every arc improves. The initial new-state
arcs reconstruct the sheet current, apply the actual load and integrate
both feet; they do not project the electric field or impose conjugacy.
They are not yet independent Green observations of the corrected new
state. Reports: ``joint-initial-mapping-spectrum-20261111.json``,
``joint-initial-sheet-ribbons-20261111.json`` and
``iteration4-physical-paths-20261111.json``.

The initial enlarged state's wider closed-patch current error against
the independent voltage reference decreases from 0.05483 to 0.03865 A
RMS. Cap error is essentially unchanged, approximately 0.091 A RMS.
These use the same physical patches and refined reference, in
``joint-initial-current-reference-20261111.json``. They remain
initial-state observations, not the corrected eight-case result.

The work corrections must themselves converge before interpreting a
spatial comparison. After the second correction the finest case has
work residual ``3.13e-9`` and wider closed-patch current error
0.03345 A RMS. An independent angular ribbon, with footpoint arcs
approximately 658--829 km long and 37--46 km from the corresponding
separator, changes from **-1.99114 to -0.43777 mV** between the first
and second corrections. Green source orders 32 and 48 agree within
``5e-9 mV`` on this comparison. The substantial change is therefore
unfinished work correction, not Green quadrature noise. Neither
intermediate value is a converged spatial error.

The same angular arc exposes additional observer uncertainty. At the
second correction, the electric Hodge observer gives -0.47211 mV;
the field evaluated without that projection gives -0.43777 mV. Holding
Fourier order 64 and longitude quadrature 256 fixed, source inverses
with 128/192/256 meridional intervals give -0.38892/-0.43154/-0.43958 mV.
These controls separate source-inversion error from the further
electric-field reconstruction error. They do not change the state,
boundary law or model resolution, and do not justify zeroing either
residual. Reports: ``joint-longitude-arc-step1-20261111.json``,
``joint-longitude-arc-step2-20261111.json`` and
``joint-arc-source-inverse-steps2-radial-control-20261111.json``.

After the third correction, scalar mapping RMS is 0.09203 mV and the
finest work residual is ``9.47e-10``. The angular Hodge ribbon changes
again, to +0.14502 mV: its circulating component is not yet stable.
The finest-state continuation applied three more corrections
of the same physical equations. Its final residual is ``1.36e-11``
and its angular Hodge ribbon is -0.02070 mV. The latter still needs a
direct-field check at that exact final state. The step-three power integration was
stopped before completion to avoid presenting it as acceptance of a
later state. Its saved fields and the eight-case checks are preserved.

The completed current comparison gives wider closed-patch RMS errors
of 0.05485/0.03163 A for degrees 15/19 at longitude order 28 and
0.05588/0.03291 A at order 32 (33 potential knots). Potential-knot
changes 29 to 33 affect these values by less than 0.0001 A. Radial
FAC refinement is therefore the effective tested direction for these
particular currents, whereas both radial and longitude refinement
improve scalar mapping. Cap errors stay approximately 0.0912 A.
The narrower near-interface patches are a separate measurement and
still give much larger closed errors, approximately 0.337 A.
Report: ``joint-balanced-current-reference-20261111.json``.

The completed direct-field checks show mixed spatial convergence:

.. list-table:: Maximum absolute defects on the fixed finite paths (mV)
   :header-rows: 1

   * - Closed FAC degree / longitude / potential knots
     - Lower loop
     - Closed ribbon
     - Cap ribbon
   * - 15 / 28 / 29
     - 0.59217
     - 1.05705
     - 2.09247
   * - 15 / 28 / 33
     - 0.41691
     - 1.05187
     - 2.09333
   * - 15 / 32 / 29
     - 0.58361
     - 1.02007
     - 2.11312
   * - 15 / 32 / 33
     - 0.40816
     - 1.01489
     - 2.11401
   * - 19 / 28 / 29
     - 0.42498
     - 0.47638
     - 2.01183
   * - 19 / 28 / 33
     - 0.52124
     - 0.46659
     - 2.01103
   * - 19 / 32 / 29
     - 0.41679
     - 0.54135
     - 2.03371
   * - 19 / 32 / 33
     - 0.51329
     - 0.53986
     - 2.03302

These are the eight states after three corrections, not the later
single-state continuation. Current-continuity defects in the finest
case are approximately ``3.1e-10 A`` closed, ``2.7e-10 A`` cap,
and ``2.3e-6 A`` on separator-crossing patches. The last normalizes
to ``1.6e-9``; current continuity is much better resolved than
electric Faraday closure. Upper-loop maxima remain about 0.48--0.51 mV.
Report: ``joint-balanced-physical-work-20261111.json``.

What has been localized
~~~~~~~~~~~~~~~~~~~~~~~~

**Spatial truncation in two directions.** In the previous corrected
state, the strongest omitted voltage moments occur immediately above
the closed-current cutoffs: radial degree 16 and longitude order 29.
After enlarging to 19/32, the strongest omitted components move to
20 and 33--34. Retained low-order errors in the initial enlarged state
still require work correction. This supports a representation-limited
contribution; it does not prove that other spatial errors vanish.

At steady state the lower free-potential tests impose
:math:`\int (\mathbf n\times\nabla_S\eta)\cdot\mathbf E\,dS=0`.
In the complete test space this is zero surface curl, so write
:math:`\mathbf E_t=\nabla_S\chi`. For a regular closed-FAC test
:math:`q`, integration by parts in its current potential then gives

.. math::

   W_q=\int F q(\chi_0-\chi_1)\,du\,dv.

Here :math:`F\,du\,dv` is the conserved positive magnetic-flux
measure and the leg signs are those of the source-current convention.
Both endpoints are on the actual traced line. The identity is not an
electrostatic replacement of the dynamic equations: it applies to
this steady test, where the magnetic-flux rate is zero.

Consequently, retained FAC tests constrain the corresponding weighted
voltage moments, not every pointwise voltage difference. Inaccurate
work leaves errors even in the retained moments; a finite current
space leaves higher moments unconstrained. The measured cliff between
degrees 15 and 16 is consistent with the latter after the former was
reduced. This is evidence for a cause, not permission to discard the
higher moments. A balanced re-solve must check both surface curl and
endpoint mapping while refining their potential and current spaces.
The circulating electric component and finite Hodge-reconstruction
error are measured separately, rather than assumed absent.

The separate potential-space test uses
:math:`\eta=q^2(1-q)^2 P_l(2q-1)F_m(v)`, with :math:`l=0,1`.
These radial functions already belong exactly to the native quintic
spline space. Only their longitude orders above 32 are missing.
The reported quantity is the work moment divided by the surface
gradient norm, expressed in mV; it is **not** an actual loop voltage.
The tests are not orthogonal, so their squared moments are not a
global error norm. Reports:
``joint-potential-test-spectrum-20261111.json`` and
``joint-direct-potential-moments-20261111.json``.
The latter forms E directly from the boundary law, with no electric
Hodge projection, and separates native-potential and current-source
work before varying the current inverse.

**Observer uncertainty is separately tested.** On the old worst arc,
two sheet-inverse rules give 1.051865 and 1.051995 mV, agreeing with the
direct Green value 1.0519995 mV. The Hodge decomposition attributes
0.9985982 mV to gradient mapping and 0.0534007 mV to circulation.
Reconstruction uncertainty reaches 0.0009482 mV on other arcs.
A corrected endpoint-orientation diagnostic changes neither direct
fields nor physical residuals; both path conventions have tests.

The independent voltage-reference controls leave discrepancies above
the measured reference sensitivity. Wider-patch current RMS errors
are 0.05483 A closed and 0.09128 A cap, versus reference Fourier
sensitivities of ``9.98e-6 A`` and ``4.27e-6 A``. Their reference
currents are 2.330 and 20.802 A RMS. These are controlled finite
comparisons, not rigorous global error bounds.

**Inherited cap-coordinate conditioning.** The old and enlarged
matrices both have estimated reciprocal conditions near ``1.4e-16``.
Sensitive directions lie in unchanged order-20 bounded cap currents,
not the added closed directions. Their source condition is ``2.01e7``.
A full-rank weighted QR coordinate change spans exactly the same
functions and makes their source condition essentially one, without
truncation.

Direct field work checks the consequence, not just the warning: one
normalized cap direction's inferred lower work differs by 2.73%,
while two physical lower-integration rules differ by 0.0045%. The
comparison subtracts the audited upper block from the old total
matrix; old/new upper-work differences can therefore contribute too.
It does not isolate floating-point loss from all work-quadrature error.
The direct test integrates K.R.K after forming the physical current. The old matrix
is only a preconditioner in the corrected solves; its error is not
automatically the corrected solution's error. Residuals in the same
well-conditioned test directions and observable changes must decide
whether stable-coordinate reassembly is needed. Controls:
``cap-coordinate-conditioning-20261111.json`` and
``cap-self-work-20261111.json``.

The same twelve conditioned cap tests give a physical-work residual
of ``1.84e-5`` relative to their driving-work norm in the previous
corrected state, versus ``1.77e-3`` in the new initial state
(``cap-stable-work-residual-physical-drive-20261111.json``). Thus the 2.73% matrix
defect does not survive at that size in these independently corrected
equations. This supports completing the current work-refinement study
before an expensive cap reassembly; it does not bound other cap
directions, upper quadrature or their Faraday reconstruction.

On the two fully corrected states used in the potential-band comparison,
these same twelve conditioned equations have relative work residuals
``2.23e-4`` before and ``2.20e-5`` after enrichment. This illustrates
why the much smaller diagonal-scaled residual is not an error bound on
every physical field. It does not diagnose a new boundary law or bound
untested cap directions. The recorded calculation is
``potential-band-conditioned-cap-work-20261111.json``.

Reproduction and remaining gates
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``closed_joint_refinement.py`` assembles source-adjoint work, retaining
both Hall directions and every old coordinate. Its inherited block
supplies preconditioning only. ``coordinated_steady_check.py``
re-evaluates every retained physical row and checks each corrected state.
That completed run is ``joint-balanced-physical-work-20261111``.
The subsequent ``potential-band-m36-l1-corrected-20261111`` retains
its finest current space and adds the 32 potential directions described
above. Its direct checks compare the fully corrected old state, the
new seed, and both complete-work corrections on identical paths.

The shared lower rule is ``192:64:256:8``; unchanged, hash-verified
upper work uses ``48:128:32``. New Green source order 32 is supported
by a 32/48 comparison, whereas orders 16/24 fail for the highest added
mode. Independent physical paths use perimeter order 12 and current
flux order 48. Arrays, source snapshots and checksums are retained in
``docs/validation/igrf_interface_transmission_2026-10-24/``.

The current focused IGRF regression run passes **1,595 tests**
(``joint-igrf-regression-20261111.xml``). Its 19 warnings concern
pytest's XML format with ``record_property``, not numerical failures.
The 76 directly affected tests also pass. Tests of identities and
manufactured cases do not replace physical convergence of this state.

The 39 directly affected full-band, spline and Hall-work tests pass
(``potential-full-band-assembly-regression-20261111.xml``). They check
exact old-field embedding, the complete added span, both Hall work
directions and the distinction between a preconditioner and a physical
solution. They do not replace large-state convergence.
The broader affected work/field/manufactured suite also passes
**190 tests** (``potential-full-band-work-regression-20261111.xml``).
``potential-full-band-20261111-run.sh`` records the subsequent audit,
corrections and same-state observers in execution order, stopping on
command failures rather than quietly advancing to an old checkpoint.

The next decision comes from the **complete-band corrected physical
observations**, not a small algebraic residual. Cap/upper and
potential-Fourier accuracy remain unresolved controls. Matching full
magnetic energy and a freshly solved dynamic trajectory remain later
gates, listed below. No result here establishes full IGRF validity,
MAGE coupling accuracy or physical validity of neglecting propagation
on fast timescales.


Recorded implementation status
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Current calculation
-------------------

The final interface-refined state has been continued into a larger
upper potential space by ``upper_refinement.py --preconditioner``.
The raw-basis QR construction fixes cancellation in nested coordinate
preparation, without changing the requested span or dropping modes.
``upper-joint-stable-continuation-20261112`` is a seed/preconditioner
preparation, not an accepted steady solution. Follow it with
``steady_work.py --state-only --reuse-upper-work`` and
``steady_work_refinement.py`` before independent path checks.
The parent remains ``interface-m20-work-continued-20261112.npz``.
The seed's independent critical probes are complete in
``upper-joint-seed-ribbons-20261112``: the largest tested cap arc
decreases from ``2.03393`` to ``1.87695 mV``, but one other arc worsens.
The complete physical-work audit is running. The ill-conditioned
preconditioner solve is not, by itself, convergence evidence.

The energy/observer audit repaired omitted local closed-spline knots in
surface moments and dynamic patch/ribbon quadrature. A manufactured
piecewise scalar verifies the correction analytically at unchanged
quadrature order. The active steady source-work rule already split
those knots; its physical state is unchanged by this observer fix.
Unchanged unit-potential energy can now be reused independently for
each boundary after exact scalar/source and geometry checks. Current
energy and trajectory validation are never inherited by that operation.
The closed-log tied-potential switch is checked too; changing it with
unchanged FAC arrays changes the magnetic scalar and forbids reuse.
The manufactured equation controls pass 32 tests in
``manufactured-equation-audit-20261112.xml``. These tests cover analytic
steady and singular dynamic fields, not acceptance of the IGRF trajectory.

Additional negative controls are saved rather than turned into code
changes: ``chart-metric-conditioning-20261112.json`` finds no near-parallel
chart-tangent or metric-cancellation problem on its sampled points, and
``cap-pole-envelope-comparison-20261112.json`` finds no consistent benefit
from replacing the current pole envelope by a common linear one.

Fixed-state controls are complete:
``interface-upper-adaptive-control-20261112`` changes the critical
upper voltages by less than ``2e-13 V`` under a 1,000-fold adaptive
tolerance change. ``interface-m20-fine-inverse-audit-20261112`` holds
upper work fixed and refines the lower inverse. Its work difference
is ``1.99e-11`` relative to the drive; the coupled sensitivity in
``interface-lower-inverse-sensitivity-20261112`` changes the critical
ribbons by at most ``0.0000793 mV``. The latter is a diagnostic
correction, not a converged new trajectory or an error bound.
``upper_faraday_tests.py`` can now observe this final state directly;
the old optional interface checkpoint remains an explicit historical
comparison, never an implicit choice of which iterate to check.

The completed interface extension is ``interface_current_refinement.py``.
It adds longitude orders 13--20 for the independently variable grazing
FAC residues and separating sheets, **64 coordinates** in total.
The previously added bounded cap currents cannot change those residues.
``steady_reference_current_spectrum.py`` finds nonzero omitted traces
in the independent steady solution after removing the geometry flux
factor; distance and derivative-step controls are saved in
``steady-reference-current-spectrum-reproducible-20261111.json``.
The lower transmission and upper cusp fields, source-work adjoints,
direct Green evaluation and potential-energy sources now follow the
actual interface width. The old fields are preserved exactly as a
subspace, and all unknowns remain free in the new solve.

The separate ``lower`` and ``upper`` stages checkpoint the new cross
work. ``solve`` continues the work-corrected parent using its physical
residual, then re-evaluates every boundary-work row. The inherited
matrix is only a preconditioner. Assembly and two physical-work
corrections are complete in ``interface-m20-corrected-20261111.npz``.
The previously worst cap arc improves from ``2.057`` to ``1.654 mV``;
the other leg's corresponding arc worsens from ``1.782`` to
``2.041 mV``. The defect is **not resolved**, despite substantially
improved upper surface loops. The final work correction changes the
first arc by ``0.019 mV``, but one closed ribbon by ``0.189 mV``.
Four further work corrections are now complete through the existing
``steady_work_refinement.py`` driver, using verified checkpoints
exported by ``interface_work_checkpoint.py``. No assembly is repeated.
The first enlarged state's independent paths remain useful solve-error
evidence; they do not validate the continued state. Its saved result,
``interface-m20-work-continued-20261112.npz``, has a complete-work
residual of ``3.08e-11`` relative to the drive. Direct cap probes still
give ``2.03393/1.66348 mV`` at longitude 0.7; their last correction is
at most ``0.00032 mV``. Continued iteration has isolated, not removed,
the cap plateau. Independent current comparisons are in
``interface-m20-continued-current-reference-20261112.json``.
All targeted probes are complete in
``interface-continued-ribbons-step4-20261112.json``; the closed arc at
longitude 4.6 also retains ``0.25056 mV`` after iteration settles.
No full-model acceptance or dynamic claim follows.
The full path report is now complete: the maximum checked cap ribbon
is ``2.041 mV``, versus ``2.057 mV`` before enrichment. Upper loops
improve from ``0.531`` to ``0.107 mV``. Patch current balances,
including separating sheets, are below ``1.63e-9`` normalized;
agreement with the independent steady current is a separate check.
The queued old-state power calculation was stopped before completion
so that energy work will target the eventual continued state instead.
Completed evidence is preserved in
``interface-m20-physical-paths-fixed-20261112.json`` and
``interface-m20-current-reference-20261112.json``.

``upper_faraday_tests.py`` finds nonzero omitted upper SH and longitude
moments above an independent electric-gradient quadrature control,
while retained tests are near roundoff. See
``upper-faraday-outside-space-20261112.json``. This locates an additional
representation limit, but does not measure its entire ribbon effect.
A subsequent upper-space solve must retain the current extension and
allow all coupled unknowns to respond.

The direct lower point observer's remaining fixed-width lifting was
also corrected. It did not enter the work solve. The original assembly
sources are archived in ``interface-assembly-sources-20261112.tar.gz``;
the interrupted pre-fix observation is not validation evidence.

The earlier fixed-space comparison used the saved, fully work-corrected state
``potential-full-band-m36-corrected-20261111.npz`` (residual
``9.44e-12``), not its assembly or first coupled seed. The independent
steady voltage references have 32 intervals and Fourier orders 36/48.
``steady_reference_comparison.py`` separates physical boundary work
from the direct transported-source identity, including both separating
sheet line measures. Lower compatibility agrees to ``5.1--5.6e-11``
under a Gauss-order control. The initial upper angle-split diagnostic
was under-integrated: the zero potential-test identity improves from
``3.17e-8`` to ``3.48e-14`` with the existing endpoint-mu rule, without
changing fields. ``steady_reference_potential_work.py`` isolates this
test without a Green integral. Upper longitude checkpoints are
hash-verified, with deterministic accumulation and single native BLAS
threads. The complete upper repeat is finished: reference/source work
agrees to ``8.64e-9`` relative, and actual upper work changes by only
``3.56e-11`` relative to the drive between orders 48 and 64. Report:
``steady-reference-upper-adapted-20261111``. Those observations retain
their original fixed space; the targeted extension is a separate run.

The earlier global inverse-load norm is not converged. A polynomial
equatorial chart misses exact grazing by about 4.23 m, generating an
artificial ideal-normal-E pole. ``steady_reference_grazing.py`` checks
the root and the bounded-extension condition without dividing by B0.n.
The exact-tangency geometry control is not silently inserted into the
old volume geometry. The unused global-projection prototype was
removed. The current comparison uses tangential E, its ordinary L2
error and direct source work; old reports retain their executed source
and are not relabelled as results of this revised diagnostic.

``steady_reference_paths.py`` compares cached physical Green fields
with exact scalar corner voltages. It attributes the largest checked
cap ribbon to lower/upper biases of -0.391/+1.666 mV. Both independent
references give the same attribution. That finite ribbon error is
separate from the equatorial norm artifact. See the public overview
for the current interpretation and remaining gates.
The voltage references themselves retain near-interface current error;
Fourier agreement at a fixed radial partition is not full reference
convergence. Never interpret historical coefficients with the current
basis merely because their shapes agree.
``steady_voltage.read_reference`` rejects a mismatching scalar-basis
signature. The new matched constrained-geometry reference changes
the main cap arc by only ``0.000026 mV``; it does not remove the
``2.057 mV`` magnetic ribbon mismatch. These are separate diagnostics,
not a switch of the magnetic state's geometry.

The completed eight-case study is ``joint-balanced-physical-work-20261111``:
closed FAC degrees 15/19, longitude orders 28/32 and lower-potential
knot counts 29/33. Every retained coordinate is free in each coupled
solve. Its corrected states are saved after three work updates;
independent Green boundary/current/ribbon checks are saved.
``joint-finest-work-continued-20261111`` completes three further work
corrections, reducing the finest residual to ``1.36e-11``.
The step-three power integration was stopped before completion: power
must be checked on the eventual state, not silently inherited from it.
Potential Fourier, cap and upper-space accuracy remain separate controls.

The preceding pilot comparison is ``potential-band-m36-l1-20261111``.
Direct E integrals identify omitted potential tests just above Fourier
order 32, despite accurately solved retained equations. Add only 32
smooth native-spline potential directions at orders 33--36, preserving
all old fields, FACs and interface traces. This is a targeted test of
the error source, not full Fourier convergence or model acceptance.
The complete-work corrections are saved in
``potential-band-m36-l1-corrected-20261111.npz`` with final residual
``2.58e-11``. Its independent physical-path and steady-power checks
are complete: closed ribbons improve partially, cap ribbons remain
nearly unchanged, and upper loops worsen slightly. Steady power
balances to ``6.34e-12`` relative; this is not volume-energy acceptance.

``potential-full-band-m36-20261111`` has assembled the complete native
radial/interface span at orders 33--36, rather than only two closed
bubbles. The same driver defaults to this full span; explicitly pass
``--radial-degree 1`` to reproduce the earlier targeted pilot. Its
1,152 new coordinates retain all old fields and use the same physical
work operations. One Fourier order per checkpoint limits memory.
The saved parent embedding is not a newly solved steady state. Its
complete symmetric form passes Cholesky and its added forward/reverse
blocks agree to ``2.54e-16`` relative; these checks do not establish
field accuracy. Its coupled audit and three work corrections are
complete, including direct physical-path and steady-power observers.
Lower loops improve, upper loops and cap ribbons do not. Steady power
balances at ``6.34e-12``/``4.42e-12`` under an upper quadrature control;
no dynamic or reconstructed volume energy is thereby accepted.

After assembly, ``potential-full-band-20261111-run.sh`` performs the
coupled audit, three work corrections, then moments, independent
voltage-reference currents, direct physical paths and steady power.
All observers use the same new corrected state; any failed command
stops the recipe. This does not launch a dynamic or volume-energy
validation before steady accuracy has been assessed.

The provider is IGRF-14 at epoch 2020, truncated at degree 13.
``igrf-snapshot-identity-20261111.json`` records its exact coefficients,
file hash and independent comparison with the saved geometry.

* ``potential_band_refinement.py`` embeds the native scalar functions
  exactly and assembles both Hall work directions.
* ``potential_band_audit.py`` starts from the already corrected old
  state and its physical residual. One coupled correction supplies a
  seed, followed by a complete physical-work audit. Reuse that audit
  with ``steady_work_refinement.py``; do not restart from the old
  approximate matrix solution.
* ``potential_faraday_check.py`` integrates physical E without an
  electric Hodge projection and varies only its current-source inverse.
  Its normalized smooth moments are not actual ribbon voltages.
* ``potential_band_paths.py`` compares the old state and every new
  work-correction iterate on the same finite paths, reusing observations from
  ``coordinated_steady_check.physical_path_checks``.
  These columns measure solve uncertainty, not time evolution.

The artifacts have distinct roles:

* ``joint-p19-m32-work-20261111.npz``: enlarged assembled matrix and
  initial state, **not** the final corrected physical solution.
  ``closed_joint_refinement.py`` adds 388 closed-current directions,
  retaining both Hall directions, potentials, caps, sheets and logs.
* ``joint-p19-m32-work-audit-20261111``: complete initial physical-work
  audit on lower rule ``192:64:256:8`` and unchanged upper ``48:128:32``.
  The assembled matrix supplies preconditioning, not the final equations.
* ``joint-balanced-physical-work-20261111.parts``: every work iterate,
  electric Hodge field and eventual corrected state/path batch.
  The matching ``.sources.tar.gz`` preserves executed numerical sources.
* ``balanced-fine-iteration4-20261111.npz``: the previous fully
  work-corrected comparison state. Its direct closed/cap ribbons reach
  1.052/2.096 mV despite small work and steady-power errors. It is
  **not** a validated dynamic trajectory or a substitute for new checks.
* ``closed-p19-m32-k128-20261111.npz``: source Poisson potentials used
  in the enlarged assembly. These are not a coupled solution. Green
  orders 32/48 agree for the highest new mode; orders 16/24 do not.

``current_degree=24`` describes padded storage, not the retained closed
FAC degree. The lower regional quintic potentials use Fourier order 36
in the full-band corrected state (32 in the earlier eight-case study),
with explicitly stored, independently conditioned spline complements.
No direction is removed by the coordinate changes. The old
``closed-p15-potential-local-stable-20261110.npz`` supplies the inherited
block of the new preconditioner, not an independently accepted matrix.

Use ``docs/source/igrf_validation.rst`` for current numerical comparisons
and acceptance gates. Earlier partial corrections, abandoned trials and
the under-integrated upper-order-32 control are historical evidence, not
alternative active implementations. No old trajectory or energy matrix
is accepted for this enlarged space. All previous results are preserved.

.. _igrf-steady-record-2026-11-11:

Steady work and representation record, 2026-11-11
----------------------------------------------------------

Moved verbatim from the current overview before the eight-case joint
radial/Fourier/potential study completed. Statements about pending
work apply to this dated record. See :ref:`igrf-validation` for the
current identified state, results and unresolved gates.

Current evidence and next decision
----------------------------------

The balanced four-case re-solve and its independent physical paths are
complete. It uses upper work order 48, not the under-integrated order-32
control described below. Closed FAC degrees 13/15 are crossed with
29/33 added potential knots. Every retained potential, current and
sheet responds, with identical physical work quadrature in all cases.
The retained work residuals fall to ``4.8e-10``--``1.5e-9`` relative
to the drive, but **joint physical convergence is not demonstrated**:

.. list-table:: Balanced re-solves, identical observation paths
   :header-rows: 1

   * - FAC degree / added knots
     - Closed lower loop (mV)
     - Closed ribbon (mV)
     - Cap ribbon (mV)
     - Cell-current RMS error (A)
   * - 13 / 29
     - 0.35145
     - 0.82747
     - 2.14157
     - 0.011813
   * - 13 / 33
     - 0.32758
     - 0.82750
     - 2.14174
     - 0.011813
   * - 15 / 29
     - 0.57663
     - 1.05650
     - 2.10058
     - 0.006928
   * - 15 / 33
     - 0.40390
     - 1.05138
     - 2.10169
     - 0.006927

Loops and ribbons are maximum absolute values on the fixed paths;
cell-current errors use the independent voltage reference described
below. Increasing FAC degree improves that cell norm but worsens the
worst closed ribbon. Wider closed-patch current error also increases,
from 0.01392 to 0.05523 A RMS. Four more potential knots do not resolve
the gradient-mapping error. This is a targeted closed-space study:
cap, upper and Fourier resolutions remain fixed. These two degrees
alone neither establish asymptotic failure nor support acceptance.

There is also a remaining iteration uncertainty: the second correction
changed the finest case's current-coefficient norm by 0.957%, despite
the small global scaled work residual. Coefficient changes are not field
errors, but they prevent declaring the iteration harmless without a
physical observable. Propagating the complete remaining work through
the same coupled preconditioner changes the worst closed ribbon by
only ``+0.000485259 mV``, from 1.051380 to 1.051866 mV. The direct
Green response therefore rules out this next correction as the dominant
cause on that path; it is not a bound on every subsequent iteration.
The report is ``balanced-remaining-work-response-20261111.json``.
Two further physical-work evaluations have now completed, without
changing any spatial space or quadrature. Their relative residuals
are ``1.36e-10`` and ``4.76e-11``. The final state is
``balanced-fine-iteration4-20261111.npz`` (SHA256
``1373ca30e3ae6fe20950ca1cbb628ab8910a059a3bae5ce7c8be7aa360d597b7``).
Report writing exposed an unrelated metadata error: a state-only parent
has no inherited assembly ``work_rule``. The writer no longer requires
that field; it records the actual physical work rules. Its completed
states and work were preserved. Report recovery verifies every update
against the saved residual and preconditioner, and retains the executed
driver and recovery source. No numerical work was repeated or altered.

Independent reference controls also finished. At 32 voltage intervals,
increasing quadrature from 16/160 to 24/224 (meridional/longitude nodes)
changes narrow closed-patch currents by ``1.01e-4 A`` RMS. Subsequently
increasing reference Fourier order from 36 to 48 changes them by
``1.03e-5 A``. These are much smaller than the magnetic solve's
``0.409 A`` discrepancy after the extra iterations. On the wider
resolved patches, the final errors are ``0.05483 A`` closed and
``0.09128 A`` cap, versus Fourier sensitivities of ``9.98e-6 A`` and
``4.27e-6 A``. The corresponding reference RMS currents are 2.330 and
20.802 A. These controls rule out the measured reference sensitivities
as the dominant explanation; they are not rigorous error bounds.
See ``balanced-reference-quadrature-control-20261111.json``,
``balanced-reference-longitude-control-20261111.json`` and
``iteration4-current-reference-20261111.json``.

The final state's mapping spectrum now identifies **both** unresolved
directions. Within closed-current orders 0--28, the flux-times-voltage
RMS is ``9.43e-9 V`` in retained radial degrees 0--15, but
``1.325e-4 V`` in omitted degrees 16--24. Independently, longitude
orders above 28 contribute ``1.035e-4 V`` across diagnostic degrees
0--40. The strongest individual modes are degree/order 16/1 and 0/29:
immediately beyond each trial cutoff. Higher longitude orders were
small on one selected ribbon, but are not small in this global norm.
These moments use mean-normalized tube-flux weighting; they are not
the unweighted voltage norm or a bound on every field error.
The directly flux-weighted voltage RMS is ``0.17955 mV``.
See ``iteration4-mapping-spectrum-20261111.json``.

This explains why another radial-only sweep cannot establish global
convergence. The next spatial control must vary closed FAC radial and
Fourier support together, with adequate potential support and unchanged
boundary laws. Existing potential, cap and upper-space errors still
need separate accounting; identifying the first omitted modes does not
prove that all other spatial errors vanish. Manufactured observer tests
now explicitly verify that an omitted radial **or** longitude voltage
can give zero retained work while a finite ribbon remains nonzero.

Source preparation for a joint degree/order 19/32 trial is complete
at Poisson rules ``64:48:128:8`` and ``128:56:192:8``; this is not
yet a coupled re-solve. Independent Green evaluations of retained
6/1 and added 16/1, 1/29, 19/32 modes use eight closed-footpoint probes.
For 19/32, Green orders 16 and 24 differ substantially, so order 24
must not be assumed adequate merely because it resolved the old
solution. Orders 32 and 48 instead agree to ``4.92e-7`` relative RMS.
Against order 48, Poisson refinement reduces that mode's error from
``2.314%`` to ``0.1386%``; for 16/1 it falls from ``0.7300%`` to
``0.05193%``. The 1/29 direction reaches ``1.10e-6`` relative RMS.
Both source controls and all point arrays are retained in
``joint-current-source-controls-20261111`` and
``joint-current-source-fine-controls-20261111``. These finite probe
checks demonstrate source convergence, not global error bounds or
convergence of the future coupled solution.

The final iteration-four state's independent steady-power check is
also complete: lower rule ``128:56:192:8`` and upper ``48:128:32`` give
``-3.51e-12`` normalized imbalance in
``iteration4-steady-power-20261111.json``. This scalar balance does
not remove the measured mapping/current errors, or validate dynamic
magnetic energy. Its physical path checks have now completed.
An additional finite-path observer reconstructs the currents, applies
the actual load, and integrates both feet without projecting the
electric field. In ``iteration4-sheet-ribbons-20261111.json``, rules
``128:56:192:8`` and ``192:64:256:8`` give 1.051865 and 1.051995 mV
on the worst closed radial arc. Their 0.000130 mV difference is much
smaller than the remaining defect. This source-inverse control is
separate from the direct-Green path check; sharing a Poisson
primitive with work assembly does not make it an independent Green
validation or impose zero voltage on these finite paths.

Direct Green order 24, with perimeter order 12, gives maximum closed
and cap ribbon defects of ``1.0519995 mV`` and ``2.0964853 mV``;
the maximum lower loop is ``0.4174889 mV``. These are the SAME
iteration-four state, in ``iteration4-physical-paths-20261111.json``.
On the worst closed arc the Hodge decomposition gives ``0.9985982 mV``
gradient mapping plus ``0.0534007 mV`` circulating field, reproducing
the direct defect within ``6.74e-7 mV``. Other edges have up to
``0.0009482 mV`` reconstruction uncertainty, so that exceptionally
small worst-arc discrepancy must not be generalized to every path.

The current attribution is
``iteration4-closure-oriented-20261111.json``. The preceding report
mixed positive-loop endpoint orientation with increasing-coordinate
field paths on two edges. Only the independently evaluated scalar
endpoint signs were wrong; direct field integrals, CF/DF path integrals
and the physical residuals are unchanged. Both input orientation
conventions now have explicit manufactured-gradient tests.

``closed_joint_refinement.py`` has assembled degree/order 19/32 by adding
388 independent closed-current directions. It contracts source-adjoint
work, preserves both Hall directions, and checkpoints the added columns.
The first 64 columns take 118 seconds on this machine. Its old work
block is a numerical preconditioner: the subsequent solve must again
evaluate every physical row. ``coordinated_steady_check.py`` now crosses
closed degree, longitude and potential knots in the same coupled form.
This does not by itself refine the potential Fourier, cap or upper
spaces; their residuals remain explicit acceptance requirements.

The saved enlarged operator is ``joint-p19-m32-work-20261111.npz``
(SHA256 ``920c039efdfe681cc2fdbd40f79ae2e9345ed5cafe3555e4f6450b8ddf24b108``).
Its algebraic residual is ``4.97e-15``; the two adjoint evaluations of
the added self-work differ by ``1.91e-7`` relative. Neither number is
a physical convergence result. The full lower-work audit on
``192:64:256:8`` is complete, with scaled residual ``7.00e-8``; it
reuses the unchanged, hash-verified upper form through an exact
coordinate embedding. Its saved electric scalars give a closed voltage
RMS of ``0.09216 mV``, versus ``0.17955 mV`` in the old refined state.
The strongest omitted radial and longitude components move from
degree/order 16/29 to 20/33--34. This supports a representation-limited
contribution but is only an **initial** solve: retained low-order
moments still need the complete work correction. It is not direct
Faraday convergence or dynamic acceptance.

``joint-balanced-physical-work-20261111`` runs eight coupled cases:
degrees 15/19, closed longitude orders 28/32, and potential knot counts
29/33, with three complete physical-work corrections. Independent
Green source order 32, perimeter order 12 and current-flux order 48
then check each corrected state. Potential Fourier, cap and upper
spaces are held fixed and remain separate convergence requirements.

The solve also exposed an inherited conditioning limitation. In
``joint-conditioning-20261111.json``, the old and enlarged equilibrated
matrices have estimated reciprocal one-norm conditions ``1.45e-16``
and ``1.36e-16``. Their most sensitive coordinate directions lie in
the same high-longitude bounded cap currents, predominantly order 20;
the closed extension is not the source of this near-dependence.
``cap-coordinate-conditioning-20261111.json`` checks those source
functions directly under the physical tube-flux weight. The order-20
family has condition ``2.01e7`` after column scaling, and its old
work block has condition ``6.33e14``. A full-rank weighted QR change
of coordinates makes the directly evaluated source condition essentially
one, with ``1.0e-9`` relative evaluation discrepancy. No singular value
is discarded, and no operator or state is changed by that diagnostic.

An analytic alternative using polar-weighted Jacobi polynomials is
also checked in ``cap-jacobi-coordinates-20261111.json``. It spans the
same bounded polynomial space and reduces the order-20 source condition
to 125.5. These controls identify a numerical coordinate issue, not a
new boundary law. A stable-coordinate work reassembly and physical
observable comparison are still required to quantify its effect on
the remaining Faraday error; a congruence of an already rounded,
ill-conditioned matrix cannot be assumed to recover lost accuracy.

The reports are ``balanced-physical-work-20261111.json`` and
``balanced-reference-currents-20261111.json``. All physical path arrays
and work iterates are retained in the matching ``.parts`` directory.
The exact executed numerical sources are archived in
``balanced-physical-work-20261111.sources.tar.gz``. The finest state
is exported without an inherited matrix as
``balanced-fine-steady-20261111.npz`` (SHA256
``da02cc2f8e9c68281ce6c3de7684f6bcdd86a94b44192b36b770d7d79de30e49``).
Its independent steady-power checks are complete. With lower rule
``128:56:192:8``, the normalized power defects are ``-3.49e-12`` and
``-1.58e-12`` at upper orders 48 and 64. Refining the lower rule to
``192:64:256:8`` at upper order 48 gives ``+2.28e-14``. Normalization is
the sum of absolute input and dissipated power, not the small residual.
Reports are ``balanced-steady-power-20261111.json`` and
``balanced-steady-power-fine-20261111.json``. These scalar balances do
not replace individual Faraday tests. Neither an older power check nor
the analytic zero steady energy rate validates a new dynamic trajectory.

An independent current/gradient identity is now checked on this exact
state in ``balanced-closed-gradient-work-20261111.json``. A prescribed
scalar voltage is common to both closed feet and vanishes with its
derivative at both region endpoints. Thus current continuity requires
the summed sheet-current work against its gradient to vanish. Radial
test degrees 0/8/16 and longitude orders 0/12/28 probe nine scales;
the actual sheet currents, not their source fluxes, enter the work.

Increasing the Poisson observer from ``64:40:160:8`` to
``128:56:192:8`` reduces the maximum individual-leg CF inversion defect
from ``2.40e-6`` to ``2.53e-8`` W per unit voltage amplitude. The maximum
conjugate work defect falls from ``2.91e-8`` to ``3.06e-10`` W.
Tied and free DF contributions separately annihilate these gradients
to below ``9e-12`` W. The net radial current is below ``3.2e-10`` A.
This supports the source inversion and scalar-gradient reconstruction
in these tested moments. It does **not** establish Faraday for the
solved electric field, or check cap/interface trace modes omitted by
these compact closed-region tests.

The experimental IGRF regression suite passed 1,577 tests, including
the optional closed-log lifting fix. Subsequent observer additions have
separate focused tests; numerical regression success does not replace
the still-incomplete physical convergence checks.

The follow-up energy audit found two additional inconsistencies, now
corrected. ``lifting_sources`` must honor the same optional closed-log
pairing flag as boundary reconstruction. ``potential_sources`` must
split at added closed spline knots before differentiating the potential
flux; crossing those knots with one interpolant silently changes the
weak source. The same knot split is retained in return-surface work.
An independent C2 manufactured potential now tests its weak-Laplacian
harmonic moments for both continuous and nodal source rules, and the
weighted-source test covers enabled, disabled and absent pairing flags.
These changes affect future energy/reconstruction evaluations, not the
completed balanced steady work or its paths. Energy for the new local
potential space must be regenerated; older energy is not its validation.
After these changes, 296 focused energy/work tests and 113 workflow/Hodge
tests passed. An additional return-surface knot test also passes.

The fully assembled reference is
``closed-p15-potential-local-stable-20261110.npz``.
Its 12,519 coordinates retain both free potentials, regular and
logarithmic FACs, and separating sheets. Closed FAC degree 15,
cap degree 12/order 20, and regional quintic potentials with longitude
order 32 are physical resolution controls; ``current_degree=24``
is a common padded storage layout, not the retained closed FAC degree.

Two distinct numerical issues have been identified:

* A nearly dependent spline complement made broad potential refinement
  unreliable. Exact knot insertion and pivoted QR select a complete,
  well-conditioned complement: the radial coefficient-map condition
  number falls from ``1.77e13`` to ``1284``. No direction is removed
  and no field or interface is smoothed. The rejected preparation is
  retained and labelled; the replacement work was assembled afresh.
* Small work-integration discrepancies are amplified by the coupled
  solve. On the original longitude-4.6 upper-apex ribbon, the fully
  assembled state's independently evaluated defect is ``+2.31393 mV``.
  Propagating independently measured regular-current, logarithmic-current
  and lower-potential row errors predicts changes of ``-0.26159``,
  ``+0.63457`` and ``-2.57696 mV``. Their sum leaves
  ``+0.10995 mV``. A coarser work audit predicts ``+0.05959 mV``;
  the 0.05036 mV difference is measured quadrature sensitivity, not
  a rigorous bound.

The second result is not just a fit to a ribbon. A two-update solve
now replaces the audited rows by independently integrated physical work
and re-evaluates them after every update. All unknowns remain free.
The scaled work residual falls from ``7.05e-8`` to ``1.56e-9``
relative to the drive. The saved physical state is
``local-stable-work-refined-20261110.npz``, SHA256
``6d555bdee54da045c9e1e1dd8d741b5c795e8ba93ad9b1fb3270da7d6417e552``.
The same 64-cell compact bulk-Faraday diagnostic falls from
0.13414 to 0.02534 mV in its specified dual norm.

Direct Green evaluation now confirms the original ribbon's improvement:
its defect is **-0.00480156 mV**, down from +2.31393 mV, without adding
spatial degrees of freedom. Source integration orders 24 and 32 differ
by 0.0763 nanovolts on this diagnostic. This is the re-solved state's
physical endpoint voltage, not the preceding linear prediction or a
retained matrix residual. The report is
``work-refined-original-ribbon-20261110.json``. It identifies the cause
of this particular discrepancy; it does not imply every ribbon improves.
Repeating the two-update solve at the coarser work rule gives
+0.0306759 mV on the identical path, observed at source order 32.
Thus the correction survives an independent work-rule re-solve; its
0.03548 mV sensitivity is larger than the fine result itself and must
not be replaced by the much smaller path-integration uncertainty.

**This is a mixed-quadrature control, not a fully reassembled operator.**
The old matrix is only a preconditioner on the replaced rows; other
rows retain their original quadrature. No ribbon, fitted electric field,
smoothing, regularization or new boundary condition enters the solve.
Its archive deliberately omits the old matrix. Broader independent
checks now give the following maxima on the original diagnostic paths:

.. list-table:: Same physical space, before and after work correction
   :header-rows: 1

   * - Diagnostic
     - Previous (mV)
     - Corrected (mV)
   * - Closed lower circulation
     - 1.70418
     - 0.44072
   * - Cap lower circulation
     - 0.27871
     - 0.13557
   * - Separator-crossing circulation
     - 1.13890
     - 0.05764
   * - Closed ribbon
     - 2.31391
     - 1.09176
   * - Cap ribbon
     - 2.24369
     - 2.08291
   * - Upper circulation
     - 0.48576
     - 0.48719

The previous column is the same-space coupled control, whose small
linear-solve differences from the direct reference are recorded
separately. The corrected fields are independently evaluated at source
order 24. Current continuity, including the sheet measure, is within
``1.62e-9`` relative. The non-improving upper circulation is retained;
the original ribbon's large improvement is not uniform convergence.

The independent steady power check balances 51.63 MW of ionospheric
loss and 426.02 MW of upper loss against 477.65 MW of input. Its net
defect is +0.0263 W at rule ``24:96:24`` and -0.00954 W at
``32:128:32``. This uses the analytic steady energy rate of zero;
it is not an independently reconstructed dynamic magnetic-energy test.
The complete lower/upper work audit is now finished. Its scaled
residual is ``3.33e-8`` relative to the drive, dominated by the upper
potential equations (``3.32e-8``); the lower-potential contribution is
``5.14e-11``. Thus a separate upper-work discrepancy remains. Its
integration rule differs from the inherited upper matrix (32 versus
48 meridional points, both with 128 longitudes and source order 32).
The discrepancy alone does not establish which is more accurate;
same-state upper-work rule checks are required. The complete-work
control has now finished as ``complete-work-refined-20261111.npz``
(SHA256 ``685d82ef7b51aa648dc4450fc7438f3e589e06aa0ac8088d481aa2097a40e858``).
It reuses the assembled upper block while re-evaluating all lower work
after each update. No inherited physical row is used in this mode;
the previous full matrix supplies only numerical preconditioning.
The complete residual falls from ``3.33e-8`` through ``1.25e-8`` to
``5.20e-9``. The final lower-potential, upper-potential and current
contributions are ``2.12e-12``, ``5.18e-9`` and ``4.19e-10``.
The independent rule check has now finished:

.. list-table:: Upper potential work on the identical order-32 state
   :header-rows: 1

   * - Meridional order
     - Relative dual work residual
     - Difference from inherited assembly
   * - 32
     - 8.88231e-9
     - 8.47640e-8
   * - 48
     - 7.74512e-8
     - 2.95098e-11
   * - 64
     - 7.74441e-8
     - 8.89924e-11

All use 128 longitudes and source order 32. The norm uses the same
upper-potential work metric. The finer rules agree with each other
and the inherited order-48 assembly, not the newer order-32 work.
Thus the small order-32 residual is not evidence of an improved
physical solution. This isolates an integration error in that control;
it does not show that the selected boundary law is inconsistent.
The report is ``complete-work-upper-20261111.json``. A new all-row
audit and solve use upper order 48 while retaining the same physical
state space and lower rule ``192:64:256:8``.

Propagating the consecutive upper-potential work differences through
the coupled reference operator changes the worst closed ribbon by
``1.73072e-8 V`` (32 to 48) and ``1.31068e-11 V`` (48 to 64).
The independently re-evaluated ribbon itself is ``1.05091694e-3 V``.
Thus this measured upper-potential integration error is far too small
to explain the remaining closed-ribbon mismatch. The response uses
an approximate operator and perturbs only the measured upper-potential
rows; it is not a rigorous bound for all quadrature errors or a new
equilibrium. The report is
``complete-work-upper-rule-response-20261111.json``.

Independent Green paths, current continuity and steady power have
now been checked on this exact state:

.. list-table:: Partial correction versus complete order-32 work control
   :header-rows: 1

   * - Diagnostic
     - Partial (mV)
     - Complete (mV)
   * - Closed lower circulation, maximum
     - 0.44072
     - 0.41478
   * - Cap lower circulation, maximum
     - 0.13557
     - 0.13636
   * - Separator-crossing circulation, maximum
     - 0.05764
     - 0.04469
   * - Closed ribbon, maximum
     - 1.09176
     - 1.05092
   * - Cap ribbon, maximum
     - 2.08291
     - 2.02663
   * - Upper circulation, maximum on the original paths
     - 0.48719
     - 0.49627
   * - Original longitude-4.6 upper-apex ribbon, signed
     - -0.00480156
     - -0.04998634
   * - 64-cell bulk-curl dual norm
     - 0.02534
     - 0.02567

This is not uniform improvement. The new current-continuity defect,
including separating sheets, is at most ``1.63e-9`` relative. The
largest normalized lower Faraday circulation is ``1.10e-5``; the
largest normalized closed-ribbon voltage difference is ``2.50e-4``.
These are specified finite-path tests, not pointwise or uniform bounds.
The new steady power defect is +0.03397 W at ``24:96:24`` and
-0.00336 W at ``32:128:32``, against 477.65 MW of input. Both checks
share the lower work rule ``128:56:192:8``; that lower-rule uncertainty
is not bounded by the upper-rule difference. The energy rate is still
the analytic steady zero, not a dynamic magnetic reconstruction.

The reports are ``complete-work-patches-20261111.json``,
``complete-work-ribbons-20261111.json``,
``complete-work-local-curl-20261111.json`` and
``complete-work-steady-power-20261111.json``. A distinct set of upper
paths has a maximum loop of 1.97961 mV. Source orders 32 and 48 agree
there to ``2.3e-13 V``; source integration is not limiting those paths.
Do not compare this maximum with the original-path upper column above.
Upper work quadrature remains a separate check; no dynamic acceptance
follows from these steady results.

The partial correction's remaining worst closed ribbon is mostly a **gradient mapping**
error: 1.03837 mV from the measured scalar-gradient field, 0.05339 mV
from the circulating field, and a 0.00000403 mV reconstruction mismatch
on that path. Its gradient contribution is attributed to:

* retained closed FAC degrees 0--15/orders 0--28: -0.000199 mV;
* degrees 16--40/orders 0--28: +1.02771 mV;
* degrees 0--40/orders above 28: +0.00729 mV.

The diagnostic degree-40 expansion leaves 0.00356 mV of gradient
reconstruction error. It differentiates the voltage after undoing the
varying magnetic-flux weight. This is not a fitted correction. The sharp
increase immediately beyond the retained degree 15 identifies a distinct
finite-current-space limitation after the amplified work error was
reduced. It motivates a coordinated current/potential refinement with
accurate work, rather than more potential knots alone. The relevant
reports are ``work-refined-closure-20261110.json`` and
``work-refined-remaining-ribbon-bands-20261110.json``.

The complete order-32 control retains the same diagnosis. Its worst
closed ribbon contains 0.99752 mV from the measured gradient field
and 0.05340 mV from the circulating field; the reconstruction mismatch
is ``-2.32e-10 V``. The weighted modal norm of degrees 8--15 is
``8.25e-8 V`` whereas degrees 16--40 contribute ``1.33e-4 V`` at
longitude orders up to 28. These modal norms are not physical ribbon
voltages; they identify the unconstrained spectral range. The report
``complete-work-closure-20261111.json`` keeps both quantities separate.

An independent steady voltage/current formulation also supplies a
necessary comparison. It shares the IGRF geometry, loads and drive,
but not the magnetic coordinates or work matrix. On the wider closed
patches used for the ribbon study, integrated-current RMS errors against
its 32-interval reference are 0.04395 A for the original assembled state,
0.05690 A after partial work correction, and 0.05480 A for the complete
order-32 control. The reference current RMS is 2.33008 A; changing its
radial intervals from 16 to 32 changes these currents by 0.0000406 A RMS.
Changing the partial correction's lower work rule from ``128:56:192:8``
to ``192:64:256:8`` changes them by 0.000572 A RMS. These measured
sensitivities are much smaller than the current discrepancy, but do not
bound untested reference Fourier, geometry or interface errors.

The original, narrower interface patches remain separately reported;
they have substantially larger current discrepancies. The wider cap
patches have about 0.0913 A RMS disagreement and 0.0537 A RMS reference
resolution sensitivity, so their interpretation is less conclusive.
Current continuity within the magnetic representation does not test
this agreement: it mostly follows from transporting its prescribed
sources. Likewise, the voltage representation imposes steady electric
mapping and must be tested through its currents. Reports are
``physical-work-resolved-currents-20261111.json`` and
``work-rule-reference-currents-20261111.json``. The balanced re-solve
must improve physical observables, not only its retained residual.

An additional approximation-capacity check now narrows that diagnosis.
On 4,800 finite closed-tube cells spanning apex radii 1.02149--1.48910
Earth radii, an unregularized degree-15/order-28 current fit to the
independent voltage solution has 0.00017527 A RMS error, whereas the
order-32 magnetic control has 0.00692483 A RMS error on those same cells.
The reference RMS is 0.23254 A. Its 16/32-interval sensitivity is
0.00000206 A RMS; independent endpoint-current disagreement is
0.00000717 A RMS at 32 intervals. Perimeter orders 8 and 12 differ by
only ``3.57e-12 A`` RMS. The fit uses source-area integrals against
reference perimeter currents, not magnetic work or ribbon residuals.

The four wider closed patches above were **not fitted**. Their current
error is 0.001045 A RMS for that degree-15/order-28 approximation,
compared with 0.05480 A for the magnetic solution. Keeping degree 15
and extending the diagnostic Fourier order to 36 reduces the held-out
error to about ``3.6e-5 A``, comparable with reference radial sensitivity.
This is evidence that the interior current space can do substantially
better than the coupled solution presently selects. It is not evidence
that all global potential, cap or interface spaces are adequate.

Increasing the fitted radial degree alone is not a sound remedy:
degree 23 slightly improves cell averages but worsens the held-out
patch error to 0.03320 A. Its polynomial/logarithmic coordinates have
large cancellations on this restricted band. No mode was truncated;
the diagnostic reports the failure rather than promoting the fit to a
physical state. Neither fitted currents nor fitted electric fields
are inserted into the coupled solve. These interior tests exclude the
separator itself, and therefore cannot settle the interface conditions.
They shift attention from raw interior approximation capacity toward
the coupled selection of current, free-potential and interface traces.
Reports are ``closed-current-approximation-q8-20261111.json``,
``closed-current-approximation-q12-20261111.json`` and
``closed-current-approximation-m36-q12-20261111.json``.

A separate steady subspace screen tests whether the closed logarithmic
family is responsible. It removes only those 49 coordinates while
re-solving all regular FACs, cap singularities, separating sheets and
both potentials. It improves the original narrow closed-patch current
error from 0.33055 to 0.03952 A RMS, but slightly worsens wider-patch
error (0.04395 to 0.04556 A) and cell error (0.006892 to 0.007597 A).
It is **not a proposed fix**. The inherited-matrix solve also emits an
ill-conditioning warning (estimated reciprocal condition ``1.40e-16``).
Retained and omitted work residuals are separately reported; neither
is an independent integration check. The report is
``regular-closed-screen-currents-20261111.json``. Closed logarithmic
currents remain in the active model. A local elliptic argument excludes
a leading closed logarithm only when the coupled boundary trace is
smooth; that hypothesis is not a general interface regularity theorem.

Why this separates two errors
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

At steady state the lower free-potential tests impose
:math:`\int (\mathbf n\times\nabla_S\eta)\cdot\mathbf E\,dS=0`.
In the complete test space this is zero surface curl, so write
:math:`\mathbf E_t=\nabla_S\chi`. For a regular closed-FAC test
:math:`q`, integration by parts in its current potential then gives

.. math::

   W_q=\int F q(\chi_0-\chi_1)\,du\,dv.

Here :math:`F\,du\,dv` is the conserved positive magnetic-flux
measure and the leg signs are those of the source-current convention.
Both endpoints are on the actual traced line. The identity is not an
electrostatic replacement of the dynamic equations: it applies to
this steady test, where the magnetic-flux rate is zero.

Consequently, retained FAC tests constrain the corresponding weighted
voltage moments, not every pointwise voltage difference. Inaccurate
work leaves errors even in the retained moments; a finite current
space leaves higher moments unconstrained. The measured cliff between
degrees 15 and 16 is consistent with the latter after the former was
reduced. This is evidence for a cause, not permission to discard the
higher moments. A balanced re-solve must check both surface curl and
endpoint mapping while refining their potential and current spaces.
The circulating electric component and finite Hodge-reconstruction
error are measured separately, rather than assumed absent.

The coordinated spatial controls are important even where they worsen:

.. list-table:: FAC degree 15, original resolved-scale diagnostics
   :header-rows: 1

   * - Added closed potential knots
     - 16-cell bulk-curl norm (mV)
     - Maximum closed ribbon (mV)
     - Maximum closed lower loop (mV)
   * - 14
     - 6.47717
     - 1.08950
     - 1.16403
   * - 29
     - 0.94279
     - 2.26961
     - 2.19242
   * - 33
     - 0.11560
     - 2.31391
     - 1.70418

These norms test specified compact functions, not every local
derivative or interface jump. Refining FAC and potential spaces
together also gave nonmonotonic ribbons; one low-degree result cannot
stand in for coupled convergence. Current continuity in the recorded
29/33-knot checks, including sheets, is better than ``1.52e-9``
relative. Cap ribbons and upper loops did not improve under closed-only
potential refinement.

The all-row audit now uses the saved cap order, rather than a hard-coded
12, and reuses each upper field evaluation. Its state-only mode avoids
constructing thousands of irrelevant unit-state checks when verifying
one physical state. Local-refinement knots are also included in the
separate Poisson-observer ribbon integration. The direct Green paths
already split those knots. The focused suite records **508 passes** in
``all-row-work-validation-tests-20261110.xml``; tests do not substitute
for the physical convergence checks.
The complete-work extension additionally passes 224 tests in
``complete-work-physics-tests-20261111.xml``, covering current/geometry,
energy identities and the singular dynamic manufactured solution.
The latest broader IGRF-focused run passes **1,564 tests** without
warnings in ``igrf-regression-cached-work-20261111.xml``. A further
31 targeted tests cover the balanced physical-work updates, exact
subspace restriction and checkpoint reuse. These tests still do not
certify the accuracy of the new solved state or trajectory.

The preceding numerical history, including failed trials and all
reported regressions, is preserved in the
:download:`10 November overview snapshot <../validation/igrf_interface_transmission_2026-10-24/overview_2026-11-10.rst>`.
Use the state hashes and report scopes, not an old sentence saying
"current" or "complete", to identify what has been validated.

.. _igrf-validation-recent-controls:

Later representation and energy controls, through 2026-10-24
------------------------------------------------------------

These sections were moved verbatim from the current validation page.
They retain their original development order and historical wording,
including references to then-current candidates and pending checks.
The first group records interface, source and coupled-solve controls;
the later lower-energy group records independent checks on an older
named trajectory. They do not describe one shared accepted solution.
Start with :ref:`igrf-validation` for the present equations, source
representation and unresolved steady-closure gate.

Interface transmission controls, 2026-10-24
------------------------------------------------

The new ``igrf_interface_transmission_2026-10-24`` audit checks the
actual conforming scalar representation on the combined-energy history,
not an older direct-Green trial. It distinguishes an admissible magnetic
sheet jump from an inadmissible tangential electric jump. The fixed-sheet
distributional conditions are n.[b]=0, n cross [b]=mu0 K_sheet, and
n cross [E]=0. With field-aligned sheet current and ideal E, internal
sheet work vanishes. Ribbon transport preserves a seed electric jump;
it cannot remove one.

Two small numerical interface errors are now localized:

* The lower free potential shares an apex-radius derivative across the
  footprint, but the two interpolated geometries did not share the
  corresponding physical derivative X_u. Their positions agree; their
  quadratic endpoint curvatures differ. A new geometry preparation adds
  one shared, independently traced Hermite datum, retaining the original
  traced nodes. Its fixed-amplitude free-potential control removes the
  electric error floor, with about 1700-fold reduction at the closest
  sampled point. This is a geometry/component control, NOT a re-solve.
* At the upper curve, direct source quadratures at orders 24/32 converge
  toward electric transmission, whereas the saved source interpolant
  retains a small nonzero floor. At the closest tested approach, the
  direct state-field discrepancy is 2.08e-6 relative and its source-order
  change is 2.02e-9. No measured jump is subtracted from any field.

The physical boundary laws and current sheets need not be changed to
explain these discrepancies. Neither finding has yet been shown to
explain the much larger local normal-Faraday defects. The 210 focused
equation/interface tests pass. The long complete-energy checks on the
unchanged combined history have been stopped, with their checkpoints
preserved, to prioritize the new steady boundary-closure check. A
new-geometry trajectory needs consistent source, work and energy
reassembly before its own validation.
See the new audit's ``README.rst`` for equations, scope and reproduction.

The source and steady rebuild described above retains all 3669 state
coordinates and recomputes lower scalar sources, direct upper work-node
sources and volume current moments on the shared-derivative geometry.
No old work or energy matrix is inherited. The steady closure is now
being checked independently before any new dynamic acceptance claim.
Current moments alone do not constitute full
magnetic energy: the lower single-layer Gram and complete toroidal source
form remain required, together with every potential/current cross term.

Independent-energy quadrature repair, 2026-10-24
------------------------------------------------

The two long independent lower-energy checks were stopped after a
reproduced floating-point failure. Their partial work is not accepted.
At observation 46084 (cap leg 1, chart angle 2.0471356412e-7,
apex longitude 0.19634954085), a positive-weight Duffy source rounded
to the identical Cartesian observation. The scalar normal-field
kernel divided by zero. No displacement floor or diagonal omission is
an acceptable repair; the normal-field diagnostic now fails explicitly.

The independent energy check instead uses the equivalent weak form
for the continuous scalar jump and its surface current:

.. math::

   K=\widehat r\times\nabla_S\chi,\qquad
   A_j(x)=\frac1{4\pi}\int_S\frac{K_j(y)}{|x-y|}\,dS_y,
   \qquad H_{ij}=\int_S K_i\cdot A_j\,dS
              =-\int_S\chi_i b_{r,j}\,dS.

Here the audit uses mu0=1. The identity follows from integrating
curl(A_i).curl(A_j) over all space with the sheet current as its
distributional source. It includes the lower ball and all cross terms.
It requires a continuous scalar trace; a discontinuous trace needs
additional line currents, not an unqualified application of this rule.
The conforming FAC-tied scalar and regional potentials are unchanged.

The single-layer kernel is only 1/r singular. Relative Duffy coordinates
retain sub-ulp longitude motion. Close Cartesian displacements are
obtained by differencing the same Chebyshev/Fourier geometry algebraically
and rationalizing its normalization, not by a tangent approximation.
No physical source, equation, trajectory, or kernel is softened.
The analytic radius polynomial is factored to give the exact lower
sphere radius at its endpoint, without cancellation of large terms.
The exact former failure now evaluates finitely. At that probe,
source orders 12 and 16 differ by at most 1.575e-5 in the sampled
vector-potential relative norms. This is local quadrature evidence,
not a completed energy budget or proof of boundary consistency.

Both independent-energy drivers now support ``--checkpoint-dir``.
Completed longitude blocks can be resumed only with matching numerical
code, input provenance, field amplitudes, dependencies and quadrature.
The reported ``integrated_surface_current`` checks the new integral's
current source; it is not the old normal magnetic flux diagnostic.

The repaired code passes 437 focused CPU tests. The actual IGRF
``single_layer_control.py`` check evaluates the nearest footprint
observation at all 128 longitudes, on both sides and both legs (512
probes). The l=0,1,2 single-layer identities have a maximum relative
error of 7.120e-7, with floating-point exceptions enabled. This probes
the full sampled footprint ring, not only the original failing point.

The independent surface and selected-equation runs were restarted in
parallel with observation order 8, 128 longitudes and near-source order
12. Their destinations are ``current-green-surface-q8-n128-near12-2026-10-24``
and ``current-green-tests-q8-n128-near12-2026-10-24``. Both use the same
unchanged combined-energy trajectory and save longitude checkpoints.
The selected-equation run reuses the independently prepared coarse
complete toroidal source form, contracted with its new test/rate
amplitudes; it does not reuse an old trajectory's pairings. These runs
were subsequently stopped before producing final energy results, to
prioritize the consistent geometry rebuild. Their 13 and 12 completed
longitude checkpoints were verified readable and retained. They are not
required for the new steady closure check and cannot validate the new
trajectory. Whole-integral refinement must instead accompany the new
trajectory's energy checks if their uncertainty affects the conclusion.

The close points here are source/observation pairs on one ionospheric
surface, not conjugate footpoints approaching one another. Quadrature
clustering compounds the chart's quadratic approach to the separating
footprint. Field lines are labelled by apex radius (through a transformed
angle) and geographic longitude AT the apex. Actual IGRF tracing gives
the conjugate endpoints; geographic longitude is not held fixed along a
line. These are field-line-adapted labels, not standard magnetic
longitude, AACGM coordinates or magnetic local time.

Combined-energy re-solve, 2026-10-24
----------------------------------------

Both energy preparations have completed. The new candidate is
``joint-complete-energy-fine-2026-10-24.npz``, SHA-256
``e214502431e3077972d1863dbc26a789c715dbbabff2aa9614f08598093e3a9f``.
It retains all 3669 coordinates and combines the physical-near lower
potential Green form with the full-source toroidal current form.
``replace_toroidal_energy.py`` subtracts the exact old toroidal Gram
before inserting the new one. Potential/poloidal fields, their cross
terms, the regular lower ball, boundary equations and forcing remain
unchanged. No modes are removed and no energy eigenvalues are clipped.

The combined matrix is positive and numerically resolves every retained
coordinate. Algebraic energy balance closes to roundoff. Neither fact
establishes independent physical consistency. A second trajectory uses
the coarser source integral, with the identical lower energy and loads:

.. list-table:: Measured quadrature sensitivity on the saved trajectory
   :header-rows: 1

   * - Comparison, measured in the fine complete-field energy norm
     - Maximum over saved noninitial times
   * - Coarse/fine magnetic state difference
     - 1.701e-5 (0.001701%)
   * - Coarse/fine magnetic-rate difference
     - 1.175e-4 (0.01175%)
   * - Rate change from the lower-only energy correction
     - 4.299% at t=1

These are sensitivities to toroidal quadrature, not bounds on all model
errors. The source-form-minus-retained-form negative-tail diagnostic
improves from -0.001695 to -0.000394 relative to the old current-block
metric; it has not vanished. The maximum coarse/fine current-block
change in that metric is 0.006792. No positivity repair hides it.

The boundary, current, complete lower-normal and complete-current
ribbon reports now identify the SAME new history. The full-source
ribbon comparison has finished, including both volume FACs and sheets:

.. list-table:: Maximum sampled relative electric mismatch, percent
   :header-rows: 1

   * - Field-line chart (angle in radians)
     - Previous trajectory
     - Combined-energy trajectory
   * - Closed, angle 0.8
     - 0.3887
     - 0.0767
   * - Closed, angle 1.3
     - 1.6893
     - 0.1332
   * - Cap, angle 0.15, leg 0
     - 0.8153
     - 0.0811
   * - Cap, angle 0.15, leg 1
     - 0.5524
     - 0.1550
   * - Cap, angle 0.4, leg 0
     - 0.4132
     - 0.0672
   * - Cap, angle 0.4, leg 1
     - 0.5075
     - 0.0376

The largest change in these reported error norms between current-source
orders 18 and 24 is 4.43e-7 (not a rigorous error bound). The largest
sampled mismatch decreases about elevenfold. ``combined_energy_diagnostics.py``
reproduces the comparisons and separates the initial steady defect,
scaled by the prescribed drive, from the additional transient defect.
The latter is at most 2.753e-4 (0.02753%) in this ribbon sample. This
decomposition diagnoses the error; **neither contribution is removed
from the solution or the total error**. The residual ribbon mismatch is
now largely the pre-existing steady-boundary mismatch.

Local lower-normal Faraday tests are a stricter, different observable.
After direct Green evaluation their dynamic-rate-normalized residuals
range from 0.41% to 5.85%. Refining the diagnostic order from 12 to 20
hardly changes them. The largest contains a 5.09% scaled steady
contribution and a 1.01% transient contribution; other probes retain
transient defects up to 1.82%. Thus steady closure matters, but it is
not the sole remaining local error. No uniform boundary/volume
consistency claim follows from the improved ribbons.

The current-moment reconstruction error remains below 9.92e-5 over the
tested radii and times, including gap fraction 0.99999, at degree 96.
This is distinct from pointwise curls of a finite harmonic representation
of delta sheets; the latter remain inaccurate physical current
observables. Boundary work at orders 24/32 agrees closely with the
evolved work. Independent volume integration with the coarser complete
toroidal form gives a balance residual below 1.83e-7, but still uses the
finite lower potential harmonics. The independent complete scalar-energy
and individual magnetic-test integrations were **stopped after the
quadrature failure described above**. That
preliminary budget must not be called the completed full-energy check.

The independent volume-energy and individual-test drivers now accept
``--toroidal-rule RADIAL SOURCE LONGITUDES``. They integrate the complete
source form on the requested trajectory, exclude its finite harmonic
toroidal contribution, and retain the separate potential/poloidal volume
integral. This avoids both double counting and comparing complete energy
with a knowingly truncated toroidal diagnostic. The experiment recipe
can also use ``--toroidal-source-energy`` to reuse a complete geometry
integral. Its current block is contracted with the NEW amplitudes;
the old trajectory's diagnostic row/column are explicitly excluded.
Geometry, source profiles, coordinate maps and file hashes must match.
The volume check uses the independently assembled coarse form while
the finer 20/20/320 individual-test integration was stopped before
writing a complete report.
The 161-test focused CPU regression run passes. The new trajectory is
**not accepted** pending the remaining independent checks and a
resolution of the local boundary accuracy limitation.

Previous candidate and diagnosis, 2026-10-23
--------------------------------------------

**There was no accepted trajectory.** The preceding history
was ``joint-piecewise-energy-q8.npz``. Its eight same-history checks
are complete, not running. The history retains all 3669 coordinates
and has a positive, numerically resolved energy matrix. That does not
establish the accuracy of that matrix or the strong boundary equations.

The saved lower-energy block now fails an independent spectral-tail
bound for the actual test/rate fields. This is stronger evidence than
disagreement between two singular quadratures. The corrected
``joint-physical-near-energy-q8-n128-near12`` matrix assembly and
conditional re-solve have restarted with the optimized source action
and resumable longitude blocks; no result from it is accepted yet.
Only lower-energy integration changes in that experiment. The separate
toroidal FAC-energy cutoff remains to be resolved.

That separate cutoff now has a quantitative source-space check.
``current_toroidal_energy.py`` integrates the unchanged conserved
volume currents and separating sheets with the complete spherical
logarithmic Green kernel. It retains every volume/sheet cross term;
radial integration measures energy, not radial transport of current.
The gap-integrated test/rate pairings for current coordinates 299/324
differ from the saved degree-96 energy by **+5.26852e-3 and -4.84400e-3**,
normalized by the saved complete magnetic test norm times rate norm.
These are errors in two weak pairings, not pointwise field percentages.

The largest measured source-integral change is 6.88e-6 on angular
refinement (order/longitudes 12/128 to 16/256). Radial refinement
8 -> 12 -> 16 gives changes below 3.88e-7 and 1.78e-8. Radial refinement
was checked on the coarser angular rule, so these are sensitivity
measurements, not rigorous joint remainder bounds. On identical radial
rules, direct and saved interpolated finite current moments agree
within 1.74e-11 in this normalization. The discrepancy is therefore
evidence of omitted toroidal harmonic energy, not current interpolation
error. ``toroidal-source-convergence-2026-10-23.json`` preserves the
comparisons and their executable reproduction.

The source-space integral passes exact ring, nonuniform curved-sheet,
mixed volume/sheet, conserved-flux and full dipole-field tests. Its
523-current single-sphere assembly agrees with independently contracted
test/rate fields within 3.29e-16 in the same normalization. The full-gap
523-current assembly at 12/128 with 16 radial nodes is complete; the
16/256 comparison is running with verified single-thread OpenMP
settings. The coarse full form is positive and reproduces the three-field
check within 2.35e-16. Its difference from the finite harmonic form has
small negative directions, however, which still require quadrature and
current-interpolation checks. The two selected tests do not certify
the whole matrix. ``retained_toroidal_energy.py`` has recovered
the exact finite toroidal form to subtract before replacement, leaving
potential/poloidal cross terms intact. Its independently contracted
control agrees within 4.68e-15 relative. No current-energy replacement
or re-solved trajectory has yet been accepted.

The final 155-test toroidal/current/spectral-energy CPU regression run
passes. ``toroidal-full-coarse-diagnostics-2026-10-23.json`` records
the full-current uncertainty checks; it explicitly does not accept the
coarse matrix or a new trajectory.

The original run was interrupted after reporting 1025 of 40960 near
observations: its throughput implied a day-scale calculation. An
eight-point, full-column benchmark now takes **11.17 s instead of
50.30 s**, a factor **4.50**, without changing either quadrature rule.
The source interpolation uses real Fourier arithmetic and contracts
the kernel with Fourier/radial weights before expanding current
columns. Dense Taylor subtraction is retained for the overlapping
free potentials. The transformed remainder action changes by
**1.21e-11 relative**; its contractions with the saved noninitial rates
change by at most **1.99e-9 relative**. These are implementation
equivalence checks, not new physics or model-convergence evidence.
The full-run speedup has not yet been measured end to end.

A runtime check found a separate oversubscription problem: this
OpenBLAS build uses OpenMP and needs ``OMP_NUM_THREADS=1``; the earlier
BLAS-specific variables alone left 14 threads per process. Redundant
current-energy jobs were stopped and the intended runs restarted once.
The full single-sphere current matrix is bitwise unchanged. The lower
eight-point benchmark changes by 1.31e-16 in its mapped action and
at most 8.00e-15 in its rate contractions; it takes 10.06 s. The lower
assembly resumes its 19 completed longitude checkpoints with that
setting. No quadrature, source or physical equation changed.

``green-assembly-baseline`` and ``green-assembly-optimized`` retain
the timings, sampled actions and profiles. ``benchmark_surface_energy.py``
reproduces the comparison. Completed longitude blocks are written
atomically; resuming requires identical recorded inputs, numerical
source files (including Kompe), and NumPy/SciPy versions. No partial
block is interpreted as a completed integral. A 336-test regression
run and the final 118 boundary/interpolation tests passed; the separate
checkpoint test also passes. These CPU audit tests are not production
JAX or full-model acceptance.

The corrected independent total-energy balance has a maximum residual
of **3.562e-6** relative to the sum of absolute energy-rate, loss and
driving terms. Individual equations expose errors that this scalar
balance conceals: the selected lower test/rate discrepancy is localized
to the lower scalar Green integral, while the current tests retain a
separate unresolved toroidal harmonic tail. Complete toroidal-current
and lower-potential ribbon evaluation leaves a sampled discrepancy of
**1.689%**; some local Faraday derivative checks are substantially worse.
These different norms do not constitute one error bound. No corrected
magnetic matrix or newly solved trajectory has yet been accepted.

The reports are ``piecewise-whole-energy-volume.json``,
``piecewise-current-tests-observation12.json``,
``piecewise-lower-tests-observation12.json`` and
``piecewise-complete-current-ribbons.json``. All identify trajectory
SHA-256 ``99bf4b4a7513c767dba4877f9f2087baf12fac6218e17f62885fa8929e574cf0``.
They precede the quadrature correction described next: their earlier
1.84e-8 energy-budget error and small symmetrized individual residuals
are superseded as accuracy claims. The corrected complete energy report
is ``physical-near-whole-energy-volume.json``. None of these checks is
silently transferred to a future re-solve.

A demonstrated Green-quadrature defect
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Selecting near source panels solely by chart adjacency misses physically
close panels beside the degenerate footprint coordinate. A hard
longitude cut also reduces the accuracy of the remaining periodic
sum. The corrected evaluator selects near panels by physical distance
and size and partitions the longitude integral with complementary C5
weights. The actual Green kernel, scalar sources, interface locations
and trial space are unchanged. The weights partition quadrature; they
do not soften the field or smooth its physical sheet.

A matched dipole regression using exact degree-1/2 harmonics failed
with the old evaluator (maximum sampled relative error 2.72e-3) and
passes the corrected bound of 2e-5. On the actual IGRF chart, four
near-footprint smooth-field probes give a maximum error 3.58e-8
(``physical-near-smooth-probes.json``). The latter uses a different
source rule and is not a full-domain error bound. Independent
reciprocity controls include both harmonics and C1 scalars with
logarithmic curvature; their directed pairings are recorded before
symmetrization in ``physical-near-reciprocity-*.json``.
Their completed joint refinement gives:

.. list-table:: Manufactured fields on the same traced IGRF sphere
   :header-rows: 1

   * - Outer order / longitudes / near order
     - Harmonic RMS error
     - Norm-scaled reciprocity defect
   * - 4 / 32 / 4
     - 2.34e-4
     - 1.07e-3
   * - 6 / 48 / 8
     - 3.15e-5
     - 5.95e-5
   * - 8 / 64 / 12
     - 8.81e-6
     - 1.22e-5

The last rule's largest sampled harmonic error is still 2.05e-4;
the four particularly accurate footprint probes must not be presented
as its global accuracy. These are manufactured fields, not the actual
trajectory's scalar remainders. Rechecking their directed pairings
is required before rebuilding the magnetic matrix.

The separate ``physical-near-high-degree-probes.json`` tests degree-24
harmonics at the same four footprint locations. Its maximum relative
error is 1.39e-7 for near orders 12, 20 and 28, with the outer rule
held fixed. This is a selected high-frequency quadrature control, not
a uniform guarantee for the model's singular fields.

The first corrected contraction of the actual saved states and rates
is complete (outer order 4, 32 longitudes, near order 8), in
``physical-near-state-rate-q4-n32-near8.json``. For the nonzero-time
state/rate pairs, the largest directed reciprocity defect is 1.16e-7
of the complete magnetic state/rate norm. However, the total energy
differs from its assembly by as much as 1.48e-4 relative, and the
independent energy-balance defect is 3.57e-6 of the absolute budget.
Good reciprocity therefore does not establish quadrature accuracy.
These contractions retain every cross term and the original trajectory;
they do not update H or re-solve it. Near-source and observation-order
refinement are still required before deciding on a replacement assembly. The
initial rate is roundoff-sized and excluded from relative dynamic claims.

The 64-longitude contraction has now completed in
``physical-near-state-rate-q4-n64-near8.json``. Relative total energies
change by at most 8.72e-10 from the 32-longitude result; dynamic pairings
change by at most 5.03e-9 of the magnetic state/rate norm. This also
includes the vertex-only grading optimization discussed below, whose
separate matched controls retain the same kernel. It is therefore not
a strictly one-parameter longitude study. Both actual-state checks
still use observation order 4 and source order 8: their agreement does
not bound those two remaining quadrature errors.

``physical-near-whole-energy-volume.json`` combines both surface checks
with newly repeated gap-plus-ball volume integrals at radial orders
48 and 64, and the same history's independent boundary work. It retains
every cross term. The combined energy differences reproduce the surface
check to below 4e-15 relative; radial refinement is negligible here.
The largest independent balance defect remains 3.562e-6 of the absolute
budget, not the earlier 1.84e-8. The corrected quadrature therefore
invalidates that earlier small energy-budget error as a current accuracy
claim, even though the saved trajectory itself is unchanged.

The independent normal-field/ribbon evaluator had a related omission:
its off-chart source panel was split at the footprint but not graded
to the physical observation/footprint separation. The same geometrically
graded vertex rule now resolves that scale without changing a source,
kernel or interface. On the traced IGRF chart, a matched degree-1--3
control at closed angle 1.55 and cap angle 0.05 gives order-8 relative
normal-field errors 3.70e-8 and 3.00e-8, down from 2.55e-6 and 1.92e-5.
Order 16 gives 1.60e-10 and 2.13e-11 there. At the much closer probes
(closed angle pi/2-0.001 and cap angle 0.001), errors remain at several
times 1e-8 and are not monotonically improving with order. These are
selected smooth-field controls, not bounds for singular sources.
The before/after reports are ``normal-neighbour-panel-control-*.json``;
each embeds its reproduction source. The unchanged trajectory's actual
checks have completed in ``physical-near-complete-normal-ribbons.json``.
The complete lower normal and ribbon vectors change by at most 4.11e-8
and 3.09e-6 relative to their respective previous vector norms.
``physical-near-recombined-current-ribbons.json`` then combines the new
lower ribbon with the unchanged same-history current and upper terms;
it explicitly checks the old combination before replacing that one term.
The maximum full-toroidal ribbon defect remains **1.6892934%**, and the
largest electric-vector change is only 1.07e-9 of its local electric
scale. This particular diagnostic defect is therefore not the dominant
dynamic mismatch at the tested locations.

Cutoff-safe individual energy comparison
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The completed lower scalar Green form replaces the lower free-space
part at each volume cutoff L, not always at the largest saved cutoff:

.. math::

   M_L^{\rm complete}
   = M_L^{\rm volume}-F_L(\chi_y,\dot\chi)
     +F_\infty(\chi_y,\dot\chi).

``current_energy_check.py`` now records these complete pairings and
both directed Green evaluations explicitly. The old single correction
array was meaningful only at the full saved cutoff. It is no longer
written: applying it indiscriminately at smaller cutoffs would subtract
lower harmonics absent from those volume integrals. The prior degree-96
results quoted above do not change. A manufactured band-replacement
test checks the subtraction at two distinct cutoffs, with cross terms.

Recombining the existing independent integrals this way exposes a
separate unresolved convergence direction. Between cutoffs 64 and 96,
the largest current-test pairing change is **2.322e-3** in the assembled
magnetic-test/rate norm; for the five lower-potential tests it is
**4.956e-6**. Radial orders 48 and 64 give the same values to the shown
precision. The common complete lower Green term cancels from this
difference: these increments measure the remaining finite current,
upper and cross-term representation, not its lower-kernel quadrature.
They are increments, not bounds on the tail above 96 or relative errors
in the electric field. ``piecewise-test-cutoff-budget.json`` retains the
individual signed pairings, test ordering and reproduction source.

The same saved 65--96 source band has now been decomposed before
pairing with the t=1 rate. For current tests 299 and 324, respectively,
the complete norm-scaled increments are +2.1248686e-3 and -1.9266437e-3;
the toroidal contributions alone are +2.1137492e-3 and -1.9251248e-3.
Thus 99.48% and 99.92% of those signed increments are toroidal.
The remaining poloidal/potential term retains every cross term and
the same-cutoff lower free-space subtraction. Radial orders 48 and
64 differ by at most 3.04e-14 in this normalization. The report
``current-band-components-65-96.json`` includes input hashes and its
executable reproduction source. This isolates a known band, not the
uncomputed tail above degree 96. It cannot explain the separate pure
lower-potential test failure, whose toroidal pairing is zero.

A source-space alternative can check this tail without increasing the
magnetic harmonic degree. On each sphere let dI=j_r dS, including
the one-dimensional sheet flux measures. Spherical inversion gives

.. math::

   H^T_{ij}=\mu_0\int_a^R dr\iint G(n,m)\,dI_i(n)\,dI_j(m),\qquad
   G(n,m)=-\frac{\log(1-n\cdot m)-(\log 2-1)}{4\pi}.

There is no extra radius-squared factor: the current measures already
contain physical area. The complete current has zero net flux; component
means must not be removed independently. This is the existing toroidal
magnetic energy, not a new physical state or load. The sheet-only form
already exists in ``sheet_toroidal_energy`` with integrated self panels.
A complete replacement must also resolve volume--volume and both
volume--sheet cross terms on the same continuous geometry. A contracted
test/rate comparison at fixed radii should precede any matrix replacement;
its convergence has not yet been demonstrated.

The older ``trace_energy_band.py`` cannot extend the current conforming
scalar representation: it projects the original analytic lifting instead
of the saved scalar interpolant. It now rejects such histories before
integration. Band reuse also checks stored scalar values, slopes and
interface traces, not only the original coefficient coordinates and
work matrix. No replacement band has been assembled with a different
source. A next high-degree control must contract the actual test/rate
fields before projection and retain the same scalar and all cross terms;
it must not silently reuse that older representation.

The corrected individual Green check is now complete at outer order 4,
32 longitudes and near order 8. It retains five lower-potential tests,
current coordinates 299/324 and bounded-cap current control 495. The raw
report is ``physical-near-individual-tests-q4-n32-near8.json``; its
explicit same-cutoff recombination is
``physical-near-individual-tests-complete-q4-n32-near8.json``.
For nonzero-time samples, all values below use the original assembled
magnetic-test/rate norm:

.. list-table:: Selected individual equations after the quadrature repair
   :header-rows: 1

   * - Test sector
     - Maximum symmetrized equation residual
     - Maximum directed reciprocity difference
   * - Five lower-potential tests
     - 9.638e-4
     - 4.932e-6
   * - Cap-current tests 299/324
     - 2.051e-4
     - 2.171e-7
   * - Bounded-cap current control 495
     - 9.707e-12
     - 0

The native harmonic control also remains small (1.974e-11). At lower
test 1284 and t=1, the magnetic-rate and boundary-work terms are
-5.610e-4 and +1.484e-3 in this norm. Their sum is 45.13% of the
sum of their absolute magnitudes. This is an individual weak equation,
not a 45% field-error claim. Earlier symmetrized row agreement concealed
large disagreement between the two directed integrals; improved
reciprocity does not preserve that apparent accuracy. However, the
new outer/source quadratures still need refinement, so these values
cannot yet determine a replacement matrix. The order-6/near-12 check
on the identical fields is now complete. Its maximum reciprocity
difference falls from 4.932e-6 to 2.951e-7, but the maximum equation
residual remains 9.766e-4 in the same norm. The largest pairing change
between these rules is 1.289e-5. The original discrepancy survives
this refinement; it does not prove that every coordinate is converged.

Localization and an independent scalar-difference check
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The disagreement can now be separated without another integration.
For lower test 1284 at t=1, replacing the saved lower free-space Gram
changes the pairing by +9.2260607302e-4 in the same test/rate norm.
The remaining independently integrated volume, upper and cross terms
differ from their assembled contribution by only 2.05e-17; independent
boundary work differs by 1.83e-10. Across all eight selected tests,
the non-lower magnetic difference is below 2.71e-15. Thus this particular
failure is localized to the lower Green form, not the time integrator,
boundary-work signs or current/upper cross-term bookkeeping at cutoff 96.
This algebraic isolation does not establish which quadrature is accurate.

There are two important qualifications to the earlier controls:

* The saved assembly's ``maximum_reciprocity_defect`` is the absolute
  symmetry defect of the final, already-symmetrized matrix. It is NOT
  an independent reciprocity check, nor an inherited result from an
  earlier integration. The actual directed regional-remainder defect
  is ``normal_action.relative_reciprocity_defect=0.2685871108``. This is
  not a 26.9% field-error estimate. Future reports name the former
  quantity ``assembled_matrix_symmetry_defect``; historical evidence
  remains unchanged.
* Coordinate 495 is the first added bounded-cap FAC, not a separating
  sheet coordinate. Its lower scalar jump is zero. The native harmonic
  test likewise has no singular remainder after harmonic splitting.
  Their good results do not certify regional Green integration.

The new ``scalar_difference_check.py`` contracts lower test 1284 and
the actual t=1 rate before integration. It includes the complete saved
free and current-tied scalar, slopes and interface traces, and splits
both observation and source rules at the saved interpolation joins.
It evaluates

.. math::

   F(p,q)=\frac{1}{8\pi a^3}\iint
      [p(y)-p(x)][q(y)-q(x)]
      \left(d^{-3}+\frac{1}{4d}\right)\,dS_y\,dS_x,
      \qquad d=|x-y|/a.

This form contains all cross terms and cancels constant scalar gauges.
It does not use tangent-gradient subtraction, preintegrated harmonic
moments or post-hoc symmetrization. Source-centered quadrature resolves
the integrable diagonal singularity; no coincident patch is discarded.
Its symmetry and positivity are structural identities, not accuracy
certificates. Compare source order, observation order and longitude
refinements, and retain the separately evaluated directed normal
pairings and flux defects. The old normal-action refinement still has
32 observation longitudes, so it alone cannot certify all regional
columns. No replacement H or new trajectory is accepted by this check.

The first whole-sphere result is complete in
``scalar-difference-lower1284-t1-q2-n16-source8.json``: 1280 observation
points, order 2 on each observation interval, 16 longitudes and source
order 8. It took 884 seconds. The complete lower test/rate pairing is
-3.5610000e-4, compared with the saved -1.3925055e-3, in the same
assembled magnetic test/rate norm. The test self-pairing is 0.987153,
compared with the saved 1.0. This coarse result supports the localized
disagreement but does NOT yet select a replacement integral.

The two directed normal pairings on that same coarse rule are
-2.6952954e-4 and -9.5977903e-5; the test's integrated normal flux is
-0.206075 in the normalized audit units. Their disagreement is a
direct warning against accepting this quadrature. The positive form's
structural symmetry does not repair those accuracy limitations. The
32-longitude run, holding the other orders fixed, is also complete.
It gives cross pairing -3.6196407e-4 and still fails the independent
bound below. Both coarse observation rules are rejected as candidate
energy values; structural positivity is insufficient. Source refinement at
two selected probes changes the cross density by 5.95e-8 and 3.57e-4
relative; that local check does not bound the integrated error.

Independent spectral-tail bounds reject the saved lower energy
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Ordinary scalar and gradient moments expose why the order-2 check is
not adequate. Its selected test's scalar squared norm is 0.0509140,
compared with the refined 0.0591135. At 128 longitudes, order 12 to 16
changes this test's scalar and gradient norms by about 2.5e-12 and
9.5e-10 respectively. Resolution of these ordinary moments does not
by itself certify the singular Green integral.

A different calculation bounds the entire omitted harmonic energy.
For a mean-free continuous H1 scalar chi on the radius-a sphere,
write S_tail and G_tail for its unresolved surface L2 and physical
gradient squared norms after degree L. The known Green multiplier
l(l+1)/[a(2l+1)], Parseval and Cauchy--Schwarz give

.. math::

   0\le F_{>L}(\chi,\chi)\le U_L(\chi)
       =\min\left(\frac{aG_{\rm tail}}{2L+3},
                   \frac{\sqrt{S_{\rm tail}G_{\rm tail}}}{2}\right),
   \qquad
   |F_{>L}(\chi_i,\chi_j)|\le\sqrt{U_L(\chi_i)U_L(\chi_j)}.

These inequalities are analytical; their evaluated bounds depend on
numerical moment accuracy, not interval-certified integration. Here
the same complete free-plus-tied scalars, shared interface values and
physical gradients are integrated independently. No assumed tail
decay, extrapolation, residual fit or added energy is used. Negative
Parseval remainders are rejected, not clipped: the first order-12,
256-longitude projection failed this check. Its report is marked
rejected, not left as a running or accepted calculation.

At degree 128, order/longitude refinements 20/384 and 24/448 change
the selected partial cross energy by only 7.85e-10 and its tail bound
by 1.20e-10. In the original assembled magnetic test/rate norm, the
resulting full lower cross energy must lie approximately in

.. math::

   [-4.897765\times10^{-4},\;-4.243481\times10^{-4}],

whereas the saved matrix gives -1.392506e-3. Its selected test
self-energy is also 1.0, above the independently bounded interval
[0.9886475, 0.9907423]. These discrepancies greatly exceed measured
moment-quadrature changes. An uncomputed harmonic tail cannot explain
the saved values. The refined normal-action cross energy, -4.627070e-4,
lies inside the interval; both coarse scalar-difference cross energies
lie outside it. Neither a corrected full matrix nor model validation
follows from passing this single test.

``lower-energy-independent-confirmation.json`` collects the comparisons,
input hashes and executable reproduction source. The ordinary moments
are in ``scalar-observation-moments*.json``; independently reprojected
coefficients, moments and bounds are in ``scalar-spectral-bound-*.json``
and matching NPZ files. This calculation changes no physical basis:
its harmonic degree controls energy integration only. The new
``harmonic_energy_tail_bound`` helper has manufactured harmonic tests
for radius factors, cross terms, the sharp first-omitted-degree bound
and rejection of inconsistent moments.

Formulation: what the weak equations do and do not establish
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a regular pure lower-potential test with jump chi and zero upper
scalar trace, integration by parts over the gap AND regular lower ball
gives

.. math::

   \langle b_\chi,\dot b\rangle
       =-\int_I\chi\dot b_r\,dS,\qquad
   \int_I K_\chi\cdot E\,dS
       =-\int_I\chi\operatorname{curl}_S E\,dS.

The failing retained test 1284 has exactly zero upper scalar trace.
Its equation is therefore a retained normal-Faraday moment, not an
additional physical constraint or a pointwise demand outside the test
space. Pure potential tests also have no nonaligned-current volume
work that could explain this discrepancy.

There is a conditional reconstruction argument for the continuum
formulation. With a solenoidal magnetic rate and the required zero
fluxes through closed two-cycles, choose E* with curl(E*)=-bdot.
On an appropriate regular domain write E=E*-grad(Phi), retaining any
topological harmonic fields if required. Boundary-normal Faraday is
the surface integrability condition for
grad_S(Phi)=E*_t-E_law,t. Ideality then requires
B0.grad(Phi)=B0.E*, whose endpoint voltage compatibility is detected
by a complete space of conserved FAC tests. Free-potential and FAC
tests have complementary roles; a square finite matrix alone neither
proves this argument nor detects every compatibility condition.

The boundary potentials initially have one integration constant per
connected physical boundary component. Only their common constant is
a pure gauge; relative constants must satisfy field-line compatibility.
Separate chart regions or hemispheres do not acquire independent
physical gauges. Simple connectivity of a shell alone is insufficient
for a global curl potential: its magnetic flux condition also matters.
The regular lower-ball extension and absence of a monopole supply
that condition in the represented magnetic space.

This regular argument is not a proof for singular sheets or grazing
IGRF lines. The electric reconstruction must still have suitable
traces and belong to the actual ideal-curl range, not merely its
closure. At a stationary separating surface, distributional Faraday
requires tangential electric continuity (or explicitly represented
singular terms); a normal electric jump need not be forbidden.
The grazing affine drive needs a bounded ideal extension, including
t.d=O(c), not just a value satisfying an equation at c=0. These are
separate validation obligations after retained equations agree.

One necessary compatibility check is already satisfied by the actual
saved forcing: its drive is d=-v cross B0/L. Thus d.B0=0 and
t.d_t=-c*d_n, with bounded d_n, hold by construction. Direct evaluation
on both cap legs, 16 longitudes and angles approaching the grazing
set gives relative defects below 1.2e-16. This rules out a spurious
1/c singularity in this prescribed drive; it does not certify the
homogeneous response, separating-sheet transmission or complete
field-line voltage compatibility. ``grazing-drive-check.json`` records
the probes and reproduction source. The drive and geometry match the
history; the current chart evaluator's different hash is explicitly
recorded. The necessary cross-product identity is independent of that
chart implementation.

The fixed potential background, thin resistive sheet, inertia-free
gap and local passive upper impedance define a defensible selected
reduction, not an exact magnetosphere model. The impedance is not
automatically transparent to general curved finite-wavelength modes.
No gap density is required to solve the reduced equations, but physical
interpretation of fast transients still needs a slow-evolution regime.
Retaining ribbon induction extends the mapping approximation in
`Laundal et al. (2025) <https://angeo.copernicus.org/articles/43/803/2025/>`_;
that paper does not establish the new boundary model's validity.

Making every boundary quantity use the same truncated SH magnetic
field is not an adequate consistency repair. The existing negative
control ``trace_loads.py`` does this and still fails physical checks:
its truncated curl need not remain parallel to B0, so ideality does
not eliminate its volume work. Preserve the common physical FAC/sheet
sources and control their numerical integrals, rather than changing
the currents to make an algebraic energy balance close.

The latest relevant regression run records **220 passes** in
``scalar-energy-bound-regressions-2026-10-23.xml``, including independent
harmonic identities for the complete free-plus-tied scalar. Ruff check/format and
the strict Sphinx build pass. The test report has one existing JUnit
metadata warning, not a numerical failure. These are CPU audit tests,
not full physical acceptance or production/JAX validation.

The steady boundary issue is separate: changing magnetic energy cannot
change the solution of :math:`Dx=-f`. Extra saved potential tests,
after removing their overlap with the retained tests using the symmetric
dissipation metric, give relative dual residuals 2.27e-6 (four added
radial knots) and 2.98e-6 (five knots). The four-knot result is unchanged
to the shown precision between work orders 24 and 32. These weak
potential tests neither establish local derivative convergence nor
test additional FAC directions. ``steady_work_check.py`` now tests
independent conserved closed-line FACs, without changing the state;
its harmonic test cutoff and both quadratures are varied separately.

The added-current checks are saved in
``piecewise-steady-additional-current-work*.json``. At fixed cutoff up
to 64, source orders 20/32 change normalized work by at most 2.51e-16;
work orders 16/24 change it by at most 3.05e-12. Longitude counts
192/256 reproduce the degree-64 values. However, the largest extra-test
residual is still cutoff dependent: 4.24e-4, 2.10e-4, 1.93e-4 and
1.43e-4 at degrees 48, 64, 80 and 96. These are work residuals normalized
by :math:`\|K_{\rm test}\|_{L^2}\|E_t\|_{L^2}`, not relative errors in
the electric field. Even the six retained-current controls still have
a maximum residual 1.03e-5 at cutoff 96. Thus these finite-harmonic test
currents are not yet accurate enough to decide the remaining closure
question. No new equation, current filter or model resolution has been
introduced to make these residuals small.

The new ``--direct`` route removes that diagnostic cutoff by integrating
the same currents with the complete surface Green gradient. Both signed
endpoints and every compact-profile join are retained; the electric
field and solved coordinates are unchanged. At work order 8 with 64
longitudes, the largest additional-current residual is 4.0715e-7.
Source orders 16/20 change those nine residuals by at most 2.29e-12.
The six retained controls change by at most 9.22e-9 and have a maximum
residual 2.83e-7. These results are in
``piecewise-steady-direct-current-work-q8-n64.json``. The earlier
order-4 control gave a maximum additional-current residual 4.02e-6;
it is not the refined answer.

The direct test also retains its full L2 current Gram. With
:math:`r_i=\int K_i\cdot E\,dS` and
:math:`G_{ij}=\int K_i\cdot K_j\,dS`, its combined residual is

.. math::

   \frac{\sqrt{r^T G^{-1}r}}{\|E_t\|_{L^2}}.

This tests every linear combination of the fifteen currents, not just
the individual columns. It is 1.3895e-6 and 1.4254e-6 for source orders
16 and 20. The unit-norm Gram's smallest eigenvalue is 0.00164; no
direction is discarded or regularized. An analytic dipole calculation
checks all five axisymmetric profiles, and rotation and overlapping-test
controls independently check signs and the dual norm.

The finer work rule (order 12, 96 longitudes, source order 20) gives
a maximum additional-current residual of 3.3081e-7 and a combined
test-space residual of 4.8536e-7. The largest change in an individual
normalized work value from the order-8 rule is 7.64e-8. The full Gram
also changes, by at most 3.05e-5 in unit-current coordinates. These
numbers are in ``piecewise-steady-direct-current-work-q12-n96-source20.json``.
They support a small finite-test-space residual, not roundoff convergence
or a uniform bound on the electric field.

This substantially reduces the apparent additional-FAC discrepancy
without enlarging the model. It does not settle all boundary-work
uncertainty, missing FAC directions, free-potential or separating-sheet
conditions, or dynamics. In particular, this diagnostic repair must not
be presented as a repair of the separately observed ribbon discrepancy.
The steady preparation has exactly the same D and f as the saved history;
an independent solve reproduces its initial coefficients to 1.13e-11
relative difference.

The final regression runs record 190 passing tests
(``direct-current-energy-regressions-2026-10-23.xml``), with the 104
energy/quadrature tests repeated after the vertex-only refinement
(``vertex-energy-regressions-2026-10-23.xml``). Near-footprint harmonic
error remains 3.53e-8, and the matched whole-surface reciprocity control
changes from 9.6485e-5 to 9.6481e-5. Its largest norm-scaled change in
any directed pairing is 1.65e-8. The refinement keeps smooth distant
rectangles intact instead of duplicating them on tiny transverse strips;
it preserves physical scalar joins and the complete kernel.
Ruff checks and the strict Sphinx build also pass. These CPU audit checks
do not assert a new production or JAX validation. Restricting the geometry
polynomial to its shared shell before differentiating avoids repeated volume work;
the full position and all three Jacobian directions agree with the
volume contraction to roundoff in independent tests.

Source and boundary-space controls
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The regenerated table did **not** fix the global Hermite interpolant.
``graded-paired-interface-control.json`` records a maximum scaled
current-continuity defect of 6.79 beside the cap footprint, despite
accurate direct Green integration at those same points. Shared values
and a correct limiting current jump alone did not control its second
derivatives. That candidate was not assembled or evolved.

The replacement uses C1 piecewise Hermite polynomials of degree at
most eleven on the SAME samples and slopes. Adjacent pieces share
sample values and first derivatives. The one-sided flux extrapolation
uses degree eleven on the adjacent half-chart, and every polynomial
join is saved as an integration breakpoint. No physical source is
filtered, moved or softened; no evolution coordinate is added.
A constant radial polynomial is removed before differentiation to
avoid cancellation near the degenerate footprint coordinate.

The completed source controls for this representation are:

* ``piecewise-paired-interior-control.json``: comparison with fresh
  Green integration at the previous eight probes. The maximum scaled
  CF continuity defect is 9.04e-6; rotated scalar gradients separately
  have zero divergence to the diagnostic accuracy.
* ``piecewise-interface-equation-control.json``: the physical
  :math:`\operatorname{div}_S K_{cf}+j_r` equation at twelve probes
  inside and just outside the endpoint pieces, using two differentiation
  steps. Maxima are 5.29e-5 cap and 3.30e-5 closed. Fresh source
  integration on the same history and probes is recorded separately in
  ``vertex-graded-source-edge-control.json``. The duplicate long Green
  replay was stopped without a completed report; it is not evidence.
* ``piecewise-paired-domain-control.json`` and
  ``piecewise-paired-domain-step-control.json``: 192 independent
  Gauss-angle/shifted-longitude probes cover both regions and both legs.
  The maximum defect is 1.516e-4; halving the differentiation step changes
  the scaled signed residuals by at most 1.53e-7.
* The sheet-jump defect decreases with approach distance; at angle
  distance 1e-5 its relative norm is 3.62e-6 north and 3.03e-6 south.
  The scalar seams remain shared by construction. These limiting checks
  are separate from the interior source equation, not a substitute for it.

The reported continuity scale is :math:`|j_r|+|K|/a`, column by column
over saved states and ODE rates, excluding the roundoff-sized steady
rate. These checks support a new assembly, not full model acceptance.
``joint-piecewise-sources.npz`` is the completed work/moment preparation
from the original component-source parent, not a trajectory. Its
degree-96 scalar moments agree between quadrature orders 32/40 to
5.83e-14 relative difference. The old lower load is removed on its
original rule; the new load uses a rule split at all polynomial joins,
including both Hall cross directions. All 3669 evolution coordinates
are retained.

``piecewise-steady-work.json`` solves the new steady equations without
using magnetic energy. Its algebraic residual is 1.84e-15. Independent
boundary-work quadrature at orders 24/32 gives lower free-potential
dual-work residuals of 1.81e-8 at both orders. The upper residual falls
from 2.35e-7 to 6.08e-9. These are retained weak test equations, not a
local Faraday, ribbon or dynamic acceptance test. The matching trajectory
and its unresolved independent checks are summarized above.

The 23 focused tests include known polynomial
derivatives through every join and absence of distant endpoint
contamination (``piecewise-source-interface-tests.xml``).
``piecewise-source-regressions.xml`` records 136 passing relevant
tests; ``piecewise-source-final-tests.xml`` repeats eight focused
source/energy controls without warnings. These are CPU audit checks,
not a claim of JAX or full-model coverage.

The independent STEADY boundary checks are **not yet satisfactory**.
``piecewise-steady-local.json`` samples 192 shifted-longitude/angle
points, at two differentiation steps. Although the current-continuity
defect is small, the maximum :math:`a|\operatorname{curl}_S E|/|E|`
is 0.500 on the closed side and 0.248 on a cap. The cap maximum occurs
where the local electric field is small; the unweighted sampled RMS
curl-to-electric-scale ratios are 0.111 closed and 0.00341 cap. These
are explicitly sampled derivative scales, not percentages of magnetic
error or converged surface integrals. Halving the differentiation step
does not remove them. ``piecewise-steady-interface.json`` separately
finds larger cap errors extremely near the footprint.

``piecewise-steady-direct-sources.json`` checks fresh Green integrals
at source orders 32/48 on four original probes. Replacing both the CF
current and transmission gradient barely changes their remaining
electric curl (relative changes below 2.2e-5 of that residual at these
points). Thus source interpolation is no longer the limiting error
THERE. This does not extend that bound to every near-interface point.
Because the tested state solves :math:`Dx=-f`, magnetic energy and
time integration cannot be the cause of this steady residual.

``closed_green_potential.py`` now uses the saved scalar sources for
its nested potential-space control, including their interface traces
and quadrature breakpoints. Its coupled solve retains and re-solves
all FACs, sheets and upper/lower potentials; it does not fit measured
curl values. ``piecewise-closed-potential-k4.json`` adds four closed
radial knots (392 independent potential coordinates) and compares both
steady solutions on the same longitude rings. The changes are mixed:
some rings improve, while the northern closed angle-1.3 ring worsens.
This is not yet a convergence demonstration. Additional domain and
localized-knot checks are now complete in
``piecewise-closed-k4-domain.json`` and
``piecewise-closed-k5-domain.json``. The five-knot case adds one knot
nearer the footprint. Relative to the original solution, the sampled
closed-side electric fields change by only 0.0131% and 0.0168%,
respectively, but their sampled curl-to-electric-scale ratios are
0.186 and 0.136, versus the original 0.111. The cap ratios are 0.00370
and 0.00205, versus 0.00341. Small field changes are not a certificate
for their derivatives, and these results do not establish uniform
convergence. Neither refinement has a magnetic energy or dynamic
certificate.

``piecewise-closed-potential-k4-q32.json`` repeats the four-knot
coupled solve with finer work integration. Its domain check changes
:math:`a\operatorname{curl}_S E/|E|` by at most 3.60e-7 closed and
5.74e-9 cap. Work quadrature therefore does not explain this remaining
steady defect. ``piecewise-steady-worst-direct-sources.json`` also
repeats fresh source orders 32/48 at the two worst domain locations:
the closed maximum changes from 0.499869 to 0.499846, and the cap
maximum from 0.248184 to 0.252087. Source interpolation contributes
there, particularly near the cap pole, but does not remove the failure.

The diagnostic now avoids computing unused legacy component derivatives
for scalar-source histories. A replay reproduces every earlier
original-probe diagnostic exactly (``piecewise-steady-cleanup-replay``).
``piecewise-coupled-refinement-regressions.xml`` records 262 passing
source, interface, work and energy tests. The seven focused workflow
and curl checks also pass in ``piecewise-check-workflow-tests.xml``.

The magnetic-energy assembly and ``run_trajectory_checks.py`` sequence
have finished. The recipe rejects unresolved energy or a changed history
and stops on a failed check command. Its eight reports distinguish
independent boundary, volume-current, complete ribbon, total-energy and
individual energy-row checks on that one history. Completion of the
commands is not automatic physical acceptance; the unresolved defects
are summarized at the start of this page.

Finite-area circulation and a regularity control
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``boundary_current_check.py`` now also integrates :math:`\oint E\cdot dx`
without differentiating the electric field. Its quadrature splits every
source and potential join. Manufactured spherical fields check Stokes'
law, orientation, radius factors and zero circulation of a gradient.
Existing pointwise results are unchanged bit for bit after sharing their
field evaluation with this check.

``piecewise-steady-worst-circulation.json`` tests rectangles around the
two worst domain locations, on both legs, with chart-angle/longitude
half-widths (0.02, 0.1) and (0.04, 0.2) radians. The largest
:math:`|\oint E\cdot dx|/\oint |E_t|\,dl` is 1.822e-4 closed and
5.557e-4 cap. These are **finite-loop circulation ratios**, not the
earlier derivative ratios or relative field errors. In particular,
the closed-side rectangles are narrow in physical distance near the
footprint. Signed area, perimeter and unnormalized circulation are
saved, so the average curl is also recoverable. Neither a narrow loop
nor a small circulation ratio can excuse an unresolved local equation.
``piecewise-steady-worst-circulation-q64.json`` repeats with order 64;
the largest order-32/64 change is 2.44e-10 of the electric line scale.
The five-knot control, ``piecewise-steady-k5-worst-circulation.json``,
improves some loops but worsens others. This is not uniform convergence.

The free logarithmic potential terms are one identified contributor to
the near-interface steady derivative error. In a local chart, let x
be signed physical distance normal to the footprint and choose
:math:`t=n\times\nabla_S x`. For the singular contribution and the
leading constant-coefficient part of the lower resistance,

.. math::

   \chi_{\log}=\tfrac12 A x^2\log|x|,
   \qquad K_{t,\log}=\partial_x\chi_{\log},
   \qquad \operatorname{curl}_S E_{\log}
       = R_{tt} A\log|x|+O(1).

This coefficient must be compatible with the logarithmic part of
:math:`-\dot b_r` and any particular-source contribution; a free
coefficient does not establish that compatibility merely by satisfying
finitely many weak tests. The identity is a local principal-part check,
not a derivation of the complete IGRF evolution operator.

The explicit ``--steady-without-logarithms`` diagnostic imposes zero
free logarithmic coefficients in a **restricted steady trial**. It
retains and re-solves every FAC and sheet coordinate. On the same
192-point domain probes, the largest scaled closed curl falls from
0.500 to 0.150, but the cap maximum only changes from 0.248 to 0.232.
The sampled RMS ratios change from 0.111 to 0.0408 closed and from
0.00341 to 0.00354 cap. At the separate near-footprint probes the
maxima fall from 0.0638 to 0.0163 closed and from 0.686 to 0.0502 cap.
See ``piecewise-steady-log-control-domain.json`` and
``piecewise-steady-log-control-interface.json``.

This is **not an accepted repair**. Some probes worsen. It also leaves
an unrestricted work residual of 5.69e-7, even though the restricted
system has residual 1.29e-15. The sampled electric fields change by
0.0280% closed and 0.00235% cap; current coordinates change by 0.0257%.
Removing these modes from the dynamic problem would discard genuine
sheet-induced curvature. The default assembly, full state space and
saved trajectory remain unchanged. The next representation question
is compatibility of singular coefficients as well as regular fields,
not simply another increase of polynomial order.

Independent electric formulation and current-work identity
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Five fresh steady electric-potential solves now compare the actual
electric vectors at the same 192 domain probes. They use the same IGRF
geometry and load laws, but no magnetic reconstruction or energy
matrix. Their files are ``piecewise-steady-electric-k8-m20.json``,
``-k16-m20.json``, ``-k8-m28.json``, ``-k16-m28.json`` and
``-k8-m36.json`` (each with the same prefix). The quintic potential
spaces vary radial interval count and longitude degree independently.

On the closed region, the largest vector discrepancy from the magnetic
steady solution remains about **2.06%**; the unweighted sampled RMS
discrepancy is 0.474%. Increasing reference longitude degree 28 to 36
changes those reference fields by at most 3.04e-5 relative. Doubling
its radial intervals at degree 28 changes them by at most 6.58e-6.
These differences are not just large derivatives of nearly identical
fields. But they are discrepancies between two approximations, not a
certified error of either one. On the caps the reference is less
settled: doubling intervals changes a local reference vector by as
much as 0.454%; the discrepancy from the magnetic solution decreases
from 1.214% to 0.926%. The sampled RMS discrepancy is about 0.0443%.

An especially useful check does not require the electric reference to
have solved its current equation. For ANY continuous field-line
potential :math:`E=-\nabla\Phi`, current conservation and ideality
require every admissible current test to satisfy

.. math::

   \int_{S_a}K_{\rm test}\cdot E\,dS
   +\int_{S_R}g_{\rm test}\cdot E\,dS=0.

``piecewise-steady-independent-current-work.json`` evaluates the
prepared CF currents and transmission gradients themselves, not the
source fluxes that would make the cancellation automatic. It includes
ten retained closed, cap and sheet current directions. All normalized
defects are below 9.13e-7 of the sum of absolute boundary pairings,
at both quadrature orders 12 and 20. This supports the consistency of
those represented current operators; it is neither a check of every
current direction nor of the magnetic energy. The manufactured test
deliberately breaks one boundary current and verifies that the defect
is detected despite using an independent electric field.

The electric reference has its OWN unresolved current regularity near
the closed equator. The original interior probes gave a maximum
current-continuity scale of 1.50e-4 for the 16-interval, degree-28
reference. Expanded approaches at angles 0.2, 0.1, 0.05, 0.025 and
0.0125 expose a maximum of **0.0404**, despite its stable electric
vectors. Two differentiation steps agree. Eight-interval references
give maxima around 0.00461 there; refinement is not uniform.
``piecewise-electric-reference-equator-control.json`` checks the
unchanged reference coefficients at these new points. Future electric
reference runs include these probes by default. Near :math:`B_r=0`,
stable E and K values cannot certify the differentiated quantity
:math:`\alpha=-\operatorname{div}_S K/B_r`.

Consequently the electric reference is a useful independent comparison,
**not ground truth** or a replacement for the magnetic model. The
remaining investigation must distinguish approximation of admissible
currents and singular trace compatibility from actual operator or
equation errors. Neither a simple deletion of logarithmic modes nor
magnetic-energy refinement has demonstrated that repair.

The final source/interface/work/energy/workflow regression run records
272 passes in ``piecewise-circulation-final-regressions.xml``. The
independent electric-reference suite adds 20 passes in
``piecewise-independent-electric-final-tests.xml``. These CPU audit
tests do not constitute full physical or JAX validation.

Paired scalar values and Green gradients give accurate Hermite
derivatives at the earlier interior probes. Shared scalar values also
remove artificial distributional jumps. However, those two checks alone
are insufficient: a separating sheet additionally requires

.. math::

   [\nabla_S\psi\cdot\nu]=-j_{\rm sheet},
   \qquad -\Delta_S\psi=j_r.

Here :math:`\nu` points from the closed region into the cap. The
candidate uses the transported sheet flux, the common scalar's
longitude derivative, and analytic curvature of the same traced chart
to specify its one-sided derivative traces. There are no fitted
Faraday rows, changed FAC amplitudes, or added evolution coordinates.
Local Hermite endpoint extensions preserve every interior scalar and
slope sample. Their knots must also split work and Green quadrature.

On the old source table this makes the current-jump defect approach
zero with distance to the sheet, rather than its previous plateau.
But independent checks **reject that table with these extensions**:
inside the first cap interval, the scaled CF divergence error can
exceed unity. Matching interface traces has not repaired the interior
source equation. This candidate has not been installed in a trajectory.
See ``flux-conforming-hermite-source-control.json`` and
``flux-conforming-hermite-edge-control.json``.

A concrete source-quadrature defect was found during this check.
For an observation just across a footprint, the Green integration
used the neighbouring chart's endpoint as its split but did not
resolve the small observation/source separation. Both the scalar and
its independently integrated gradient could therefore be inaccurate
near that interface. The corrected rule grades the Duffy radial
coordinate to the actual geometric separation; distant longitude
rectangles are not redundantly subdivided. It changes neither the
kernel nor the physical source, and uses no displaced observation or
singularity cutoff.

The closest closed-side IGRF probe confirms this correction: its
maximum scaled current-continuity defect falls from 1.451 to
5.54e-7, using source order 32 instead of the old order 40. The cap
side exposes a second scale: the long Duffy triangle away from a
near-footprint vertex must resolve the transition from linear to
quadratic physical distance. Grading that scale gives 2.62e-6/2.68e-6
at orders 24/32 at the first, closest cap probe, instead of about
one percent. These are source controls on the old states/rates, not
re-solved dynamics. ``duffy-graded-source-edge-control.json`` records
the first correction; ``vertex-graded-source-edge-control.json``
completes the two-scale control on both legs and at three distances
on each side. The maxima are 2.68e-6 on the cap and 5.57e-7 on the
closed side. These are direct source checks, not checks of the
interpolated scalar's second derivatives.

An independent axisymmetric dipole test uses current conservation,
not a Green reference: equal grazing-cap profiles give
:math:`K_\theta=-2/(aR\sin\theta)` in the source-free closed region.
The graded rule passes on both sides at orders 12/20; the ungraded rule
is explicitly shown to be less accurate. Source-area, first-moment and
logarithmic integral tests also cover the graded rule. The full
24-by-128 operator-table regeneration is complete in
``joint-graded-paired-operators40-v128.json`` and its scalar archive.
Independent interior and interface controls of that new interpolant
must precede a re-solve. The source grid
and all 3669 evolution coordinates remain unchanged. This is a
quadrature correction, not yet evidence of dynamic-model acceptance.

IGRF evaluation now batches large quadrature arrays and evaluates the
gradient before values to reuse its Legendre calculation. Tests verify
all magnetic/manufactured fields, leading axes, batch bounds and reuse;
there is no new cache or physical approximation. The 269-case broader
source/energy regression run passed before the second grading change.
The latest 81-case focused run covers both grading scales and the
batched field evaluator (``vertex-graded-focused-tests.xml``). Ruff
and a warning-as-error documentation build also pass.

The complete lower-potential energy-test integration on the OLD history
has finished (``conforming-lower-tests-observation12.json``). Its worst
dynamic residual divided by test-field norm times rate-field norm is
1.154e-5; measured relative to individual signed pairings it reaches
4.30%. Thus a small norm-scaled energy residual must not be described
as uniformly accurate individual equations.

The current-row and total complete-Green checks on that SAME old
history are now complete. ``conforming-current-tests-observation12.json``
checks 29 current directions. At magnetic degree 96 the largest dynamic
residual is 3.09e-7 in the test-field/rate-field norm scale, or 0.0656%
relative to the sum of absolute magnetic and boundary-work pairings.
Radial orders 48/64 agree. The degree-64 result is substantially worse;
the comparison does not bound the omitted magnetic tail or untested
current directions.

``conforming-whole-energy-volume.json`` includes the independent
lower-Green replacement and all represented cross terms. Its largest
normalized total-energy balance defect is 2.47e-9 with boundary work
order 24, or 1.97e-9 with order 32. Neither this small scalar balance
nor the selected individual rows resolves the local boundary/ribbon
failures below. These results cannot be transferred to a new trajectory.

Corrected trajectory: independent checks still reject acceptance
----------------------------------------------------------------

``joint-conforming-energy-q8.npz`` is now a completed re-solve of the
3669-coordinate trial, starting from its own steady state. It uses
the same conforming lower scalar in moments, work and magnetic energy.
The energy matrix is positive and resolved above roundoff without a
rank filter or regularization. The algebraic energy balance closes
within 1.02e-15, but **the correction does not resolve the independent
boundary/ribbon mismatch**.

The independent boundary residual uses the saved state and ODE rate,
not time differencing or a magnetic rate inferred from electric curl:

.. math::

   r_F=\widehat{\mathbf r}\cdot\mathcal B\dot x
       +\operatorname{curl}_S\mathbf E(\mathcal Kx,t).

Here the magnetic reconstruction :math:`\mathcal B`, the sheet-current
evaluation :math:`\mathcal K`, and the boundary electric law are evaluated
separately. The weak evolution solves retained integral equations;
it does not impose this local identity at the off-grid probes.
The independent magnetic pairings sum the potential and current fields
before taking products, retaining their cross terms.

The new checks all identify this history by its SHA-256. Fresh
volume-current integration at gap fractions 0.45, 0.97 and 0.99999
agrees with the reconstructed Ampere current through degree 96 to
at most 9.54e-5 of the tested current norm, including the dynamic
rates. Source orders 64 and 96 change those moments by at most
3.22e-10. This is a finite harmonic-moment check including the sheets,
not a pointwise current certificate at a singular interface.
The report is ``conforming-volume-currents.json``.

The complete lower-potential and toroidal-current ribbon checks give
maximum closed/cap defects of 1.689%/0.617%, respectively. They retain
the full sheet and volume toroidal integrals and the finite degree-96
poloidal/upper continuation. These are essentially unchanged from
the old 1.694%/0.626%, not a converged solution of the mismatch.
The records are ``conforming-complete-normal-ribbons.json`` and
``conforming-complete-current-ribbons.json``.

The source-consistent lower boundary check exposes two distinct
approximation errors:

* Interpolating the prepared Cartesian CF-current components does not
  preserve :math:`\operatorname{div}_S K_{cf}=-j_r`. At the worst
  closed probe, its scaled dynamic-rate defect is 9.05%. Fresh Green
  evaluation reduces that same defect to 2.72e-8. Analytic
  differentiation agrees with the finite-difference diagnostic;
  the conforming lifting and free rotated gradients separately have
  zero divergence to diagnostic accuracy. This is not an additional
  FAC or a failure of field-line transport.
* Continuity of the scalar lifting alone does not establish accurate
  derivatives. At cap angle 0.15, leg 1, the complete normal-Faraday
  defect is 35.393% with the prepared conforming scalar. Replacing
  only its gradient evaluation by a fresh physical source integral
  reduces this to 0.725%; also evaluating CF currents directly gives
  0.722%. The closed-region maximum remains about 3.115% with both
  direct sources. Source orders 32/48 and differentiation steps
  2e-4/1e-4 are separate controls, not a re-fit.

These diagnostic substitutions **do not repair the saved trajectory**:
its work and energy still use its recorded source representation.
The former local boundary diagnostic used freshly integrated sources,
whereas work used interpolated tables. Comparing those evaluations
without naming the distinction obscured this error. The new diagnostic
retains the prepared evaluation and the two direct substitutions
separately. See ``boundary_current_check.py``,
``conforming-boundary-current-sources.json`` and
``conforming-both-boundary-sources.json``. Its curl stencil has
independent spherical-harmonic sign/radius tests in both chart
orientations (``boundary-current-probe-tests.xml``).

An existing, more accurately integrated scalar/gradient table provides
a useful **candidate**, not a replacement trajectory. Its Hermite
evaluation agrees with fresh-source electric curls to 2.6e-8 of the
normal-rate norm at the closed probes and 2.82e-4 at the cap probes.
The largest scaled CF continuity defect falls to 7.61e-5.
However, its independent endpoint limits still have scalar jumps
(up to 1.41e-7 of the fixed-source RMS at a footprint), and its cap
grazing-angle derivative is not exactly zero. These small mismatches
cannot be dismissed at an idealized interface: they can generate
artificial singular fields. The same candidate must have controlled
interface traces before use in work, moments and energy. See
``conforming-paired-source-interface-control.json``. It adds no
evolution coordinates and makes no endpoint repair in the diagnostic.

``conforming-whole-energy-finite-volume.json`` independently integrates
the total magnetic fields and their cross terms. With boundary work
order 32, the maximum normalized total-energy balance defect decreases
from 5.375e-5 at magnetic degree 64 to 1.632e-7 at degree 96. Radial
orders 48/64 agree to roundoff. This calculation retains the finite
lower harmonic continuation: it does not yet replace that part by the
complete lower Green integral, nor certify individual test equations.

The potential, current-test and whole-energy results are summarized
above. They do not establish full acceptance of this trajectory.
The next representation must demonstrate source derivative and
interface accuracy before another complete energy assembly; increasing
the magnetic cutoff alone cannot fix these source errors.

The boundary-work and spectral-energy regression modules pass all
130 NumPy/fallback cases, including the manufactured curl checks.
``corrected-trajectory-check-tests.xml`` records the run. Ruff and
the warning-as-error Sphinx build pass. These verify the diagnostic
implementation and documentation, not full physical acceptance.

Consistent-source assembly and steady controls
----------------------------------------------

``joint-conforming-sources.npz`` now prepares the corrected lower
scalar source consistently for harmonic moments and boundary work.
It deliberately contains **no total energy matrix or trajectory**.
``surface_energy.py`` assembled the matching full lower Green energy
for the corrected trajectory above, solved from its own steady state.
The FAC coordinates, separating sheets, transported current field,
upper load and prescribed drive are unchanged.

The lower potential moments are recomputed from the corrected scalar
itself, rather than retaining moments of the older direct-source
approximation. Orders 32 and 40 agree to 1.41e-11 in relative
coefficient norm; the change from the older moments is 5.22e-5.
Increasing the longitude rule from 256 to 320 changes the moments
through degree 96 by only 7.41e-14 relative
(``conforming-source-controls.json``).
An independent manufactured quadrupole test compares the chart
projection with global Gauss--Legendre projection, including a
constant gauge.

The lower-work update retains all three terms

.. math::

   \delta D_{ij}
   =\int_{S_a}\left(
       \mathbf K_i\cdot R\,\delta\mathbf K_j
       +\delta\mathbf K_i\cdot R\,\mathbf K_j
       +\delta\mathbf K_i\cdot R\,\delta\mathbf K_j
     \right)dS .

Here :math:`\delta\mathbf K=\widehat{\mathbf r}\times
\nabla_S\delta\chi`. Both Hall cross directions are required;
neither the resistance nor the work form is symmetrized.
The difference is integrated on the original assembly rule, leaving
the unchanged upper contribution intact. A separate finer-rule
calculation then tests its accuracy.

``joint-conforming-steady-check.json`` solves :math:`Dx=-f`
without using any magnetic energy matrix and reintegrates the two
boundary work forms:

.. list-table:: Relative dual work norms of free-potential tests
   :header-rows: 1

   * - Quadrature order
     - Lower boundary
     - Upper boundary
   * - 16
     - 2.97e-11
     - 2.50e-4
   * - 24
     - 3.57e-9
     - 2.35e-7
   * - 32
     - 3.66e-9
     - 6.08e-9

The lower order-16 rule reproduces its assembly, so its especially
small residual is not independent convergence evidence. At order 32,
total loss and drive work agree to 1.2e-13 relative to the loss.
These are **steady, retained-test-space checks**, not pointwise
boundary accuracy, current-test validation or a dynamic energy
certificate.

The boundary, direct lower-normal, ribbon and independently contracted
Green-energy readers now recognize the saved conforming-source
representation. They differentiate that same scalar. In particular,
the lower electric-field probes do not silently substitute freshly
integrated Green sources for the interpolant used in the solve.
Accuracy of that interpolant against the underlying source integrals
remains a separate requirement.

The matching energy assembly and solve are complete. Independent
boundary, current and ribbon results are summarized above; individual
energy-row and whole-energy checks are still outstanding.
The old trajectory's certificates cannot be carried over.
The implementation snapshot is ``conforming-assembly-sources.tar.gz``;
the source-control report records its SHA-256. The focused CPU audit
suite passes 126 tests, with a separate passing check that steady
boundary work does not require or manufacture magnetic-energy data.

Nonconforming scalar-source interpolation
-----------------------------------------

A new check identifies a real representation error, not a new
physical interface condition. The independently interpolated
FAC-tied lower scalar potentials have small jumps between charts.
The underlying Green potentials are continuous there: the permitted
sheet produces a kink in the scalar, not a scalar jump. For
:math:`\mathbf K=\widehat{\mathbf r}\times\nabla_S\chi`, an unintended
jump :math:`[\chi]` instead introduces an additional line current.
Locally, on the cap side at physical distance :math:`d`,

.. math::

   b_r^{\mathrm{artificial}}\sim-\frac{[\chi]}{2\pi d}
   \qquad(\mu_0=1).

At the two closest cap probes of the observation-order-twelve rule,
this prediction agrees with the direct rate-field spike within
0.85% north and 0.96% south over the four dynamic samples. The
separations are approximately 3.8e-10 in normalized radius units.
These are extreme near-interface probes, **not** the probes defining
the broader 2.955% Faraday discrepancy. The finding does not yet
explain that entire discrepancy.

The candidate correction is a conforming scalar interpolant:
shared equator/footprint values are the least-squares common trace
of the two extrapolations, and each cap pole has one scalar value.
Endpoint cardinal polynomials vanish at every original Gauss node,
so all source samples remain unchanged. At cap grazing,
physical distance is proportional to :math:`\mu^2`; the known kink
and grazing lifting permit :math:`\mu^2,\mu^3,\ldots`, not an
artificial linear :math:`\mu` term. The endpoint polynomial therefore
also enforces :math:`\partial_\mu\chi(0)=0`. Gradients are obtained
by differentiating that same scalar, rather than interpolating three
unrelated components.

This is a numerical choice of a common trace, not an exact evaluation
of the physical endpoint potential. Its accuracy still needs source
refinement checks. It changes no physical sheet width, resistance,
or model equation and introduces no dynamical coordinate. Tests
check sample preservation, shared values, derivatives, constant
gauges and an unchanged smooth spherical scalar.

``green_probe_check.py`` compares the near/distant energy quadrature
with independently graded whole-source integration. Its
``--conforming-lifting`` control changes reconstruction on the
**unchanged old history**. It is not a new model validation.
Before a new evolution is accepted, the same scalar representation
must enter magnetic energy, harmonic moments, boundary work and
field reconstruction; every required cross term must be retained.
Changing only a plotted field or reusing the old energy certificate
would not be a consistent fix.

The completed conforming probe control reduces the two extreme
cap rate-field norms from 2.497e-4/1.854e-4 to
2.459e-6/2.102e-6 (the same four dynamic samples and normalized
magnetic units). Whole-source orders twelve/twenty change the
corrected norms by 0.054%/0.098%; the interface scalar values now
match to roundoff.

This also exposes a separate source-quadrature defect. The original
near/distant split did not grade the neighbouring chart by its
distance from the observation. There is no coincident source in
that chart, but its integral is nearly singular. Subdividing only
that existing source panel geometrically, starting at the actual
physical separation, changes neither the field nor the global grid.
At the same probes:

.. list-table:: Fast normal field versus whole-source order twenty
   :header-rows: 1

   * - Local source quadrature
     - North cap
     - South cap
   * - Original ungraded, order 8
     - 49.46%
     - 49.12%
   * - Neighbour-graded, order 8
     - 0.0668%
     - 0.1518%
   * - Neighbour-graded, order 20
     - 0.00304%
     - 0.00286%

The two closed-side footprint probes also agree within 0.008% with
whole-source order twenty after grading. Independent circular-wire
Biot--Savart tests check both the local jump-field sign and the
cross-chart quadrature. Evidence is
``regional-green-conforming-probes.json`` and
``regional-green-conforming-graded-probes.json``. These are
reconstruction controls on the old trajectory, not a new boundary,
current or energy certificate. The consistent moment/work preparation
is now complete as described above. Its matching magnetic-energy
assembly and trajectory are also complete; the new independent
checks do not establish physical acceptance.

Boundary-equation consistency audit
-----------------------------------

Lower-boundary Faraday is not an additional equation missing from
the magnetic weak formulation. Choose a test field that is potential
in the gap and lower ball, with scalar jump :math:`\psi` on the lower
sphere and zero scalar trace on the upper sphere. In the audit's
:math:`\mu_0=1` magnetic units, integration by parts gives

.. math::

   H(y,\dot x)=-\int_{S_a}\psi\,\dot b_r\,dS,\qquad
   \int_{S_a}\mathbf K_y\cdot\mathbf E_I\,dS
      =-\int_{S_a}\psi\,\operatorname{curl}_S\mathbf E_I\,dS.

The lower ball is essential in the first identity: its boundary
term combines with the gap term to give the scalar *jump*. Current
and potential cross terms are also essential. The upper test work
vanishes because its scalar trace is zero. Thus the tested evolution
equation is exactly

.. math::

   \int_{S_a}\psi\,
      (\dot b_r+\operatorname{curl}_S\mathbf E_I)\,dS=0.

The analogous upper-potential test isolates upper Faraday. Independent
solid-harmonic tests verify both signs and the current cross terms.
This identifies the required consistency identity; it does not prove
convergence of a finite regional basis or existence of the full ideal
gap electric field.

``trace_checks.py`` now retains signed weak-field coefficients rather
than only band norms. On the unchanged full reference, the measured
degree-33--96 dynamic residual has 82.2% of its squared norm in
geographic orders 0--12. Within 10 degrees of the separating
footprints lies 27.5% of that dynamic squared norm, versus 76.4% of
the steady squared norm. The footprint neighbourhood occupies 29.2%
of the sphere. The resolved dynamic residual therefore does not
have the same strongly footprint-concentrated pattern as the steady
one. This is a statement about the measured band, not the omitted
tail or a proof that interface errors are absent.

The signed evidence is ``joint-surface-energy-signed-weak.json``;
``joint-surface-energy-residual-location.json`` records localization
with a Parseval check below 1.4e-14 relative. Localization now includes
geographic orders above 48, which the older diagnostic's fixed bands
did not report.

It is important not to identify this finite-band residual with the
complete local one. At closed angle 1.3, leg 0, the cutoff-96 normal
rate and electric curl differ from their direct evaluations by 17.0%
and 16.4% of the direct dynamic-rate norm. Much of this cancels:
the projected residual is 0.229%, versus the direct 2.955%.
These are evaluations of the same history, not different solutions.
Neither a small weak residual nor a small whole-state energy error
alone establishes local boundary consistency.

Individual regional energy rows
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The complete lower Green check now tests individual free-potential
coordinates as well as FAC coordinates. It contracts physical fields
before integration, independently of the matrix assembly, and keeps
the unsymmetrized Green pairing so that a reciprocity error remains
visible. The history and its ODE rates are unchanged.

The previous observation-order-four diagnostic was inadequate for
these individual rows, despite its small whole-trajectory energy
error. With source order eight fixed, increasing observation order
from four to twelve gives:

.. list-table:: Disagreement with the observation-order-eight assembly
   :header-rows: 1

   * - Lower coordinate
     - Observation order 4
     - Observation order 12
     - Observation order 16
   * - 1088
     - 3.353%
     - 2.607%
     - 2.789%
   * - 1284
     - 9.092%
     - 0.106%
     - 0.136%
   * - 1431
     - 10.048%
     - 0.449%
     - 0.449%
   * - 1529
     - 21.538%
     - 0.543%
     - 0.631%

These are norms of the differences in the symmetrized magnetic
pairings, divided by each row's assembled magnetic-rate norm over
the four nonzero-time samples. They are **not** percentages of
total energy or pointwise field error. In the less cancellation-
sensitive product of assembled test-field and rate magnetic norms, the finer
check's largest discrepancy is 1.14e-5. The native-harmonic control
agrees to roundoff. Independently integrated boundary work agrees
within 4.04e-7 of each selected row's magnetic-rate norm.

At observation order four, raising source order eight to twelve
barely changes the result. Refining the observation integral is
therefore essential, not interchangeable with refining the source
singularity. The finer observation rule also reduces the difference
between the one-sided and symmetrized Green pairings to at most
0.0113% of the row scale. Nevertheless, coordinate 1088 does not
show a convincingly small successive observation change. The
regional energy assembly is not yet certified by these tests.

The records are ``lower-tests-regional-energy-q8-q12.json`` and
``lower-tests-regional-energy-observation12.json``. These checks
retain the same finite degree-96 upper/current contribution; they
do not certify omitted current tails or every energy-matrix
direction. They identify a remaining quadrature uncertainty, not
yet the cause of the complete 2.955% local Faraday discrepancy.
No evolution has been re-solved using the finer quadrature.

``lower-tests-regional-energy-observation16.json`` continues this
unchanged-history control. The largest successive row change from
order twelve to sixteen is 0.183% of its assembled magnetic-rate
norm, while disagreement with assembly reaches 2.789%. The maximum
product-of-magnetic-norms-scaled discrepancy is 1.27e-5.
This is not a uniformly converged certificate. In particular, the
scalar-source interface defect described above invalidates an
unqualified extrapolation of the old Green-energy quadrature:
a nonzero scalar jump represents a line current with logarithmically
divergent local magnetic energy.

The ongoing controlled step is consistent assembly with the conforming
scalar representation, followed by refinement of both integration
variables. Any assembly change requires a new solve and boundary,
current and energy checks on that new trajectory. The older
whole-state energy certificate is insufficient for that decision.

Controlled trial refinement and direct current-normal fields
------------------------------------------------------------

The corrected toroidal reconstruction now gives a meaningful
trial-space comparison. Closed FAC degree four to five reduces the
worst tested closed ribbon error from 4.80% to 1.69%. Independently,
bounded cap FAC degree four to five reduces the worst cap ribbon
error from 2.51% to 0.63%. Refining independent lower harmonics from
24 to 32 barely changes either ribbon result. These are re-solved
histories from their own steady states, not evaluations of an old
history in a more favourable basis.

All controls are restrictions of the same complete energy/work
assembly. Regional potentials, original balanced currents, separating
sheets, upper potentials, physical loads and forcing remain. Retained
cross terms are not dropped. In particular, the cap control keeps
each bounded profile's entire mean-balanced coordinate; it does not
remove an endpoint current or impose independent zero currents.

The local lower Faraday diagnostic also had an unresolved
**poloidal-current magnetic cutoff**. Even with the complete lower
potential restored, varying just this cutoff from 24 to 96 produces
large oscillations at some probes. Consequently its original 3.660%
maximum must not be described as a converged strong-equation defect.

``current_normal_check.py`` evaluates the particular-current radial
field directly from the same curved FACs and zero-width sheets.
It uses the existing analytic segment Biot--Savart integral, with
independent transverse and curve quadrature refinement. The radial
Green returns have zero radial magnetic field identically; no radial
conducting field lines are introduced. Potential fields, electric
curl and saved ODE rates are unchanged.

In physical units the independently evaluated quantity is

.. math::

   \dot b_r(\mathbf x)
   =\widehat{\mathbf r}\cdot\left[
      \frac{\mu_0}{4\pi}\int_{\rm gap}
       \frac{\dot{\mathbf j}(\mathbf y)\times(\mathbf x-\mathbf y)}
            {|\mathbf x-\mathbf y|^3}\,dV
      +\frac{\mu_0}{4\pi}\int_{\rm separator}
       \frac{\dot{\mathbf K}_{\rm sep}(\mathbf y)\times(\mathbf x-\mathbf y)}
            {|\mathbf x-\mathbf y|^3}\,dS
      +\nabla\dot\psi(\mathbf x)\right].

Here ``dot(j)=dot(alpha)*B0`` uses the saved ODE rates and fixed
geometry; ``psi`` contains the magnetic potential contributions.
This calculation does not obtain its answer from ``-curl_S(E)``
or from temporal differencing. Each radial Green-return contribution
is proportional to a cross product with ``x``, so its dot product
with ``x/|x|`` vanishes.

The resulting time-independent current-normal maps are reused for
all five histories. The complete lower potentials are evaluated
separately on each history. This gives:

.. list-table:: Fixed-geometry trial comparison
   :header-rows: 1

   * - Lower native / closed FAC / cap FAC degree
     - Closed ribbon maximum
     - Cap ribbon maximum
     - Lower local Faraday maximum
   * - 24 / 4 / 5
     - 4.796%
     - 0.630%
     - 1.745%
   * - 24 / 5 / 5
     - 1.697%
     - 0.626%
     - 3.348%
   * - 32 / 4 / 5
     - 4.798%
     - 0.630%
     - 2.702%
   * - 32 / 5 / 4
     - 1.699%
     - 2.510%
     - 3.027%
   * - 32 / 5 / 5
     - 1.694%
     - 0.626%
     - 2.955%

Ribbon errors use the local electric-vector scale; the Faraday column
uses each probe's dynamic normal-rate norm. They are different norms,
not percentages of the same quantity. The six ribbons and eight lower
probes do not establish uniform spatial accuracy or singular-interface
limits. The current-normal fields use source order 24 and 256 curve segments;
refining 18/24 transverse order changes the normal rates by at most
2.92e-5 of their dynamic norm across these histories, and 128/256 curve
segments change them by at most 6.04e-6. These finite refinement
estimates do not bound the separate potential-source or geometry error.
The propagated adaptive-sheet error estimate is below 5.44e-8 in the
same normal-rate scale. Endpoint E and its curl use source order 32
on every history. The initial new controls used order 24; their
current-continuity checks exposed that unequal diagnostic resolution.
The final comparison reuses their unchanged magnetic integrals with
newly evaluated endpoint fields, after verifying that the integral
reproduces each original ribbon record.

An additional order-32/48 endpoint control on the full reference
history changes E by at most 2.85e-9 relative and its curl by
1.10e-6 in the dynamic normal-rate scale. The sampled current-continuity
defect falls below 2.15e-6, but the lower and upper Faraday maxima
remain 2.955% and 1.160%. Thus this endpoint quadrature cannot account
for the remaining boundary discrepancy.
``trial-refinement-endpoint-uncertainty.json`` preserves the vector
and curl differences, not merely changes in residual magnitudes.

``trial-refinement-matched-endpoints.json`` records the common
quadrature, all probe errors, field changes and matching history
hashes. ``trial-refinement-summary.json`` is the preceding
unequal-endpoint-quadrature control, not the final table. Each new
history has its own independent energy and boundary-work calculation:
energy differs from assembly by at most 2.98e-6 relative, and the
normalized power defect is below 6.87e-8. These checks retain the
lower ball and all cross terms, with volume orders 48/64 and direct
lower Green integration at observation order four/source order eight.
They do not certify every direction of the assembled energy matrix
or omitted current/upper magnetic tails. The sampled endpoint
current-continuity defect is below 1.44e-4 in its current/radius
scale; it is not a full-volume Ampere certificate for these new
histories.

There is therefore **current-space convergence evidence for the
ribbons, but not simultaneous convergence of the boundary equations**.
In particular, lower harmonic refinement eliminates the weak
degree-25--32 defect (0.1397% to 0.00103% in the full dynamic-rate
scale), while the total degree-1--96 defect increases from 0.7482%
to 0.9070%. Independent diagnostic quadrature changes are below
3.3e-12 in that scale. Enlarging the harmonic test space satisfies
the newly retained equations but does not yet control the remaining
trace error. Choosing the coarser model because one maximum happens
to be smaller would not resolve this.

The remaining priority is the coupled boundary-potential/current
representation and its unresolved trace equations, not another
increase of the diagnostic magnetic cutoff. A missing compatibility
condition has not been excluded by these finite tests. The successful
current-space refinements also do not prove that such a condition is
missing, or justify changing the physical load.

Latest trajectory: full lower-potential Green energy
----------------------------------------------------

The complete lower scalar-jump energy has now been assembled and the
same 3669-coordinate model re-solved. All 523 FAC/sheet coordinates,
boundary laws, forcing and steady initial state are retained. This is
a numerical representation change, not a new physical closure.
The corrected trajectory is ``joint-surface-energy-q8-moments40.npz``,
SHA-256
``99a08893e4101c63436080e2404e5dae8d164c6ea1b9520f20535423f5efe0e7``.
It is **experimental, not an accepted full-model validation**.

The lower energy is evaluated from the actual boundary scalar, including
its current-tied lifting and every cross term. Native harmonics are
integrated analytically; the remaining scalar Green integral uses
source-centred Duffy patches around coincident and neighbouring sources.
Upper reflection and the prepared upper/current terms are retained.
No magnetic degree is increased, no energy is fitted to a residual,
and no eigenvalue is shifted or removed.

The first candidate reused observation order eight for the smooth
harmonic cross moments. That was insufficient: its low-harmonic
Faraday equations acquired errors despite those tests being retained
explicitly. ``surface_moments.py`` reintegrates these ordinary
surface moments at orders 32 and 40, retaining the expensive singular
remainder Gram unchanged. Their re-solved histories agree to
2.62e-13 in the boundary-work norm. No equation residual enters this
correction. Future full assemblies require a separate
``--moment-order`` so the two quadratures are not conflated.

The previously underrepresented pure-potential direction now has energy
7.06135e-6, compared with the independent surface estimate 7.01597e-6.
The preceding cutoff-96 value was 4.29676e-7. The new discrepancy is
0.647%, rather than a factor of 16.33; the independent estimate still
has source-quadrature uncertainty. This verifies improvement in that
specific direction, not a uniform operator-error bound.

Singular integration matters. With observation order four, the candidate
matrix remains indefinite and is rejected without evolving it. At order
eight, with the same source order eight and 128 longitudes, its smallest
diagonally scaled eigenvalue is positive, 6.15e-8. The unsymmetrized
Green pairing's reciprocity defect decreases from 11.7% to 0.813%.
Positivity allows an experimental solve; it does not establish
quadrature convergence of the entire matrix. Simply refining latitude
in the ordinary product rule did not resolve its two-dimensional
singularity.

The preceding ``joint-surface-energy-q8-v128-near8`` candidate and its
diagnostics remain as evidence of the underintegrated cross terms;
they do not validate the corrected history. Current, boundary and
independent energy checks must all identify the corrected hash above.
The excellent finite-volume energy budget of the preceding
harmonic-energy history below is not its certificate either.

On the corrected history, the completed checks give:

.. list-table:: Matched-trajectory checks
   :header-rows: 1

   * - Observable
     - Maximum tested defect
     - Scope
   * - Current moments, states / rates
     - 5.248e-5 / 9.525e-5
     - Degrees 1--96; four radii; explicit sheets
   * - Lower weak Faraday
     - 0.9070%
     - Degrees 1--96; full dynamic-rate norm
   * - Upper weak Faraday
     - 0.8226%
     - Same norm; substantial steady contribution
   * - Lower local Faraday
     - 3.660%
     - Complete lower potential, finite current cutoff; superseded above
   * - Upper local Faraday
     - 1.160%
     - Sampled dynamic-rate norm
   * - Independent magnetic energy
     - 3.031e-6
     - Relative to assembly; coarser observation quadrature
   * - Independent power budget
     - 6.943e-8
     - Normalized by the sum of absolute power terms

The independent energy combines newly integrated volume fields with the
lower Green correction:

.. math::

   W_{\rm complete}=W_{\rm volume,96}
      +W_{\rm lower,Green}-W_{\rm lower,harmonic,96}.

The same identity is used for its time derivative. The volume fields
are summed before products, preserving all potential/current cross
terms and the lower ball. Volume orders 48/64 agree to roundoff.
Source orders 8/12 in the singular correction change total energy by
at most 5.74e-8 relative. Smooth harmonic moments reuse the separately
converged 32/40 calculation; they are not independently recomputed by
this singular-quadrature check. The upper/current omitted tails and
operator-wide singular error remain outside these estimates.

``joint-surface-energy-q8-moments40-validation.json`` records the
matching history, diagnostics, hashes and limitations.
``-independent-energy.json`` retains every volume/source/boundary
rule combination instead of selecting the most favourable budget.

Boundary-work orders 96/112 change the weak residuals by at most
3.28e-12 lower and 2.74e-9 upper, relative to the same rate norms.
Thus ordinary diagnostic quadrature does not explain these residuals.
The retained lower bands 1--16, 17--24 and 25--32 improve to
1.95e-5, 1.05e-5 and 1.03e-5 after the smooth-moment correction.
The source-interpolant/continuation comparison is recorded separately
in ``surface-source-moment-consistency.json``; its small remaining
current-lifting discrepancy is not silently fitted away.

The steady boundary error is a separate issue from energy quadrature.
In ``H dx/dt = -D x - f``, the steady equation is ``D x + f = 0``.
Changing ``H`` cannot repair an unresolved steady curl. That requires
checking the boundary trial/test representation and interface
conditions, rather than another energy-only refinement.

The local lower check now includes the entire scalar jump, including
the FAC-tied potential. Source orders 8/12 are compared on the same
history. Its particular-current field and smooth upper reflection
retain their prepared representation; this is not a claim that every
magnetic contribution is evaluated without truncation. Using only the
old finite lower-potential continuation instead gives a misleading
18.90% maximum on this history.

The initial finite-continuation ribbon checks give 7.151% closed and
2.167% cap. Restoring the complete lower-potential field in those
ribbons, described below, does not remove that discrepancy.
The subsequent current-test audit below isolates a large additional
error in the **toroidal current reconstruction**. Its complete Green
evaluation reduces the tested maxima to about 1.69% closed and 0.63%
cap without changing the trajectory. The earlier finite-cutoff
ribbon residuals are therefore not reliable measures of the ODE's
physical accuracy.
**Full validation is not established**: the higher-mode boundary
closure and complete volume/ribbon reconstruction still need a
converged comparison. Passing implementation tests does not override
these physical acceptance failures.

Independent steady closure and complete lower ribbon
----------------------------------------------------

The steady magnetic solve has algebraic residual 4.36e-14 relative.
Independent reintegration of **all retained free-potential tests**
gives relative dual work norms 3.19e-9 lower and 1.16e-11 upper
at quadrature orders 48/64. The measured steady curl is therefore not
an inaccurate linear solve or a substantial failure of those retained
test equations. That calculation did not reintegrate FAC test rows;
selected FAC equations are checked independently below.

``steady_electric.py`` supplies a separate reference calculation.
Stationary Faraday and ideality require

.. math::

   \mathbf E=-\nabla\Phi,\qquad \mathbf B_0\cdot\nabla\Phi=0.

Use one potential on each connected tube, with a shared value at the
separating junction. Keep independent transverse derivatives there.
Invert the same lower resistance and upper impedance away from exact
grazing, without a normal-field floor. Current continuity then requires

.. math::

   \int_{S_a}\nabla_S\psi\cdot\mathbf K\,dS
   +\int_{S_R}\nabla_S\psi\cdot\mathbf g\,dS=0.

The signs follow from ``div(K)=-alpha*B_r`` at the lower sphere and
``div(g)=alpha*B_r`` at the upper sphere. Field-line flux conservation
cancels their endpoint contributions, including the separating sheets.
This is an independent **steady** reference, not a replacement dynamic
model or an extra production object. Constructing a gradient does not
validate it: local FAC continuity and junction fluxes are checked
separately.

With quintic radial splines, eight intervals and apex-longitude order
28 (1937 coordinates), the reference differs from the magnetic steady
electric field by at most 0.1244% at the recorded probes. Increasing
longitude order from 20 changes those reference fields by at most
0.0164%; doubling the radial intervals at order 20 changes them by
0.00127%. These separate refinements are not a uniform error bound.
The largest sampled endpoint-current mismatch is 4.46e-4 relative to
the sum of the two endpoint current/radius scales. At chart distance
0.005, the two sampled junction-current sums are 4.39e-5 and 5.85e-6
of the sums of absolute branch fluxes. Finite-distance and equatorial
limits still require care; no singular limiting trace is declared
validated by these samples.

The full lower-potential field is now evaluated in the ribbon by
analytically differentiating its scalar double-layer integral. Taylor
subtraction and exact harmonic addback handle the near-sheet kernel;
there is no shifted sheet or fitted correction. The comparison retains
the same ODE rates, currents, upper reflection and boundary electric
fields. Manufactured solid harmonics check all components.
Source orders 8/12 and ribbon orders 48/72 have been evaluated.
The worst closed/cap defects remain **7.1755%/2.16693%**.
Thus the omitted lower-potential tail was a real diagnostic omission,
but it was **not the main cause** of the dynamic ribbon discrepancy.
The particular-current and upper continuation remain finite.

Matching records are ``joint-surface-energy-q8-moments40-steady-tests.json``,
``steady-electric-p5-k8-m28-q16.json`` and
``joint-surface-energy-q8-moments40-complete-ribbons.json``.
They support the steady closure at the tested scales while leaving the
dynamic consistency test open; none changes ``full_model_accepted``.

Individual current equations and a toroidal reconstruction error
----------------------------------------------------------------

``current_energy_check.py`` checks the **bilinear** weak equation

.. math::

   \int_{\rm gap+ball}\mathbf b_y\cdot\dot{\mathbf b}\,dV
     +\int_{S_a}\mathbf K_y\cdot\mathbf E_I\,dS
     +\int_{S_R}\mathbf g_y\cdot\mathbf E_M\,dS=0.

The test field is independent of the actual state. The boundary
electric field includes the prescribed drive; the Hall contribution
is retained, not symmetrized away. Volume fields are summed before
pairing, including every potential/current cross term. Tests with a
lower scalar jump also receive the complete lower Green correction.
No state, ODE rate or boundary law is fitted to the result.

The three reports ``current-tests-closed-p5.json``,
``current-tests-cap-sheet-near8.json`` and
``current-tests-minimum-energy-near8.json`` check 16 closed-current
coordinates, 13 cap/sheet coordinates, and four current tests with
energy-minimizing free potentials respectively. The last change is
only a choice of test field: it preserves the current while exposing
possible cancellation with potential fields. The tests are **selected
directions, not an operator-wide certificate**.

At magnetic cutoff 96, independently integrated magnetic pairings
differ from the assembly by at most 3.04e-14, 4.37e-6 and 1.03e-6,
respectively, normalized by the assembled norms
:math:`\|\mathbf b_y\|\,\|\dot{\mathbf b}\|`. The zero-rate initial
sample is not divided by that norm. Boundary work is also reintegrated
at orders 24/32. Smooth lower harmonic moments retain their separate
32/40 check; the singular current-test Green check uses source order
eight and observation order four. These results provide no evidence
for a missing energy cross term large enough to explain the original
ribbon defect, but they do not bound every energy direction or tail.

``ribbon_components.py`` instead holds the complete lower potential,
ODE rates and endpoint electric fields fixed while separating the
current field from the regular upper continuation. At the worst closed
probe the ribbon defect at cutoffs 48, 64, 80 and 96 is 2.88%, 4.10%,
4.82% and 7.18%. Nearly all of this variation is in the **toroidal**
current field. The upper potential is essentially unchanged there.
Thus the magnetic reconstruction used by the old ribbon comparison
was not converged, despite its small integrated energy error.

The replacement follows the exact spherical Ampere inverse:

.. math::

   \mathbf b_{\rm tor}=-\widehat{\mathbf r}\times\mathbf K_r,
   \qquad \nabla_S\cdot\mathbf K_r=-j_r,\qquad
   \psi(\mathbf n,\mathbf m)=-\frac{\log(1-\mathbf n\cdot\mathbf m)}{4\pi}.

Here :math:`\mathbf K_r=\nabla_S\int\psi\,j_r\,dS` is a
mathematical surface inverse, **not an added physical conducting
sheet or radial field line**. The source is the actual transported
FAC flux, including the independent separating sheets. Direct
source-conforming quadrature evaluates this Green field without a
harmonic truncation, sheet thickness, spectral filter or fitted tail.
Its spherical-mean subtraction cancels in the globally balanced
physical current combination.

The sheet contribution is a one-dimensional longitude integral.
The volume contribution is a two-dimensional integral on each
physical sphere. For closed-source turning points use
:math:`u=r+(R-r)\sin^2\psi`; the cap retains its declared grazing
coordinate. These substitutions resolve the original sources rather
than changing their current profiles. Geometry is independent of
the time history, and the calculation contracts all saved rates
together before integration.

The finite-kernel addition theorem, an analytic latitude-current ring,
and the manufactured volume current
:math:`\mathbf j=\mathbf B_{\rm dipole}` independently check signs,
normalization and the radial measure. The last case gives
:math:`b_\varphi=\sin\theta/r^2` in the audit's unit-dipole convention.

Restoring only the complete toroidal **sheet** field reduces the worst
closed defect to 3.08%. Restoring both sheets and volume FACs reduces
it to about 1.69%, and the cap maximum to 0.63%, on the **same**
``99a08893...`` trajectory. Some smaller probe residuals increase:
the replacement is not selected to minimize an error. With the
complete toroidal field held fixed, the worst closed residual stays
between 1.685% and 1.703% as the remaining poloidal/upper cutoff varies
from 32 to 96. This is substantially more stable than the old test.

The final controls are ``ribbon-complete-toroidal-q24.json`` and
``ribbon-complete-toroidal-q18-r48.json``. Increasing volume-source
order 18 to 24 changes the reconstructed electric vector by at most
5.36e-6 of the same local electric scale; changing ribbon order 48
to 72 at fixed source order 18 changes it by at most 9.20e-7.
These compare the **vectors**, not merely changes in the scalar
residual norm. The worst defects at source order 24 are 1.69364%
closed and 0.62603% cap. Thus ordinary quadrature uncertainty in this
replacement is much smaller than the residual mismatch. These finite
refinements are not bounds on every unrepresented poloidal mode.

The complete Green integrand and a high-degree partial-sum kernel
need different quadrature resolutions. The finite direct-source
comparison saved by the driver is therefore explicitly not certified
by convergence of the complete Green integral. Do not attribute its
unresolved difference to the radial interpolator.

This fixes a substantial **reconstruction** problem, not the remaining
finite-space physical mismatch. Lower/upper boundary Faraday errors
are not repaired by changing a toroidal field, since that field has
zero radial component. Full-model acceptance remains false. Any
further current/potential trial refinement must use the corrected
ribbon evaluation and recheck its own currents and complete energy;
it must not fit the remaining ribbon residual or reinterpret the
old cutoff oscillations as physical convergence.

Controlled closed-current refinement
------------------------------------

``current_space.py`` holds every boundary potential, both cap FAC
spaces, both sheets, and the complete energy assembly fixed. It omits
only the 41 highest closed-FAC radial-degree-five coordinates,
re-solves the resulting degree-four equations from their own steady
state, and embeds the trajectory in the original physical field
representation. This is a nested resolution experiment, **not a
proposal to remove those currents from the model**.

The degree-four history is ``joint-surface-energy-closed-p4.npz``,
SHA-256
``51692175e975b386d8db00a686c7fbe54345c39bcf6ca756dcbe67246fd01784``.
Both histories use identical diagnostic rules, times, geometry, loads
and magnetic continuation:

.. list-table:: Fixed-potential-space current refinement
   :header-rows: 1

   * - Observable
     - Closed degree 4
     - Closed degree 5
   * - Largest closed ribbon defect
     - 9.8245%
     - 7.1510%
   * - Largest cap ribbon defect
     - 2.1649%
     - 2.1668%
   * - Largest lower steady curl, relative to local E/r
     - 0.1833%
     - 0.5974%
   * - Current-moment defect, states
     - 5.871e-5
     - 5.866e-5
   * - Current-moment defect, rates
     - 1.168e-4
     - 1.157e-4

The current maxima include **all** tested bands 1--48, 1--80 and
1--96, not only the complete 1--96 band in the earlier table. Fresh
source orders 64/96 change these moments by at most 3.26e-10.
The ribbons use the same finite continuation in both columns; the
complete-lower replacement above is a separate diagnostic.

The degree-four trajectory also has its **own** independent energy
record, ``joint-surface-energy-closed-p4-independent-energy.json``.
Volume orders 48/64 and lower-source orders 8/12 give a maximum
3.029e-6 relative difference from its assembled energy. All eight
combinations with boundary-work orders 32/48 close the normalized
power budget within 6.923e-8. The source refinement changes energy by
5.732e-8 relative; volume refinement changes it by less than 3e-15.
These checks retain every cross term in the declared hybrid
representation, not the omitted upper/current tails. They do not
borrow the degree-five history's energy certificate.

The added closed-FAC modes improve these *finite-cutoff* ribbons but
not the steady curl uniformly, and leave the cap discrepancy essentially
unchanged. The subsequent toroidal reconstruction check above shows
why this table must not be interpreted as a strong-form convergence
demonstration. The selected bilinear energy checks have now been made;
the degree-four history still needs its own complete-toroidal ribbon
evaluation before drawing a new current-space convergence conclusion.
No constitutive change or fitted correction is justified by this
experiment.

Preceding trajectory: current repair, not full acceptance
---------------------------------------------------------

The old 81--96 current band has been rebuilt with the current source
integrator, 40 rather than 32 radial samples, and a matching complete
energy form. The model was re-solved, not merely re-evaluated.
The physical trial, all 523 FAC/sheet coordinates, boundary laws and
forcing are unchanged. The state changes by at most 2.15e-8 relative
in the boundary-work norm compared with the earlier cutoff-96 run.

On this **same new trajectory**, the largest tested degree-1--96
current-moment defects fall from 5.89/11.73 to 5.25e-5/9.53e-5 for
states/rates. These are relative ratios. The checks use four radii,
including two close to the upper sphere, and independent source orders
64 and 96. This is not a claim of pointwise current accuracy or full
distributional interface validation. Source preparation and radial
resolution both changed; the improvement is not attributed solely to
the extra eight radial samples.

The complete volume energy agrees with its assembled Gram form to
7.5e-15 relative. Combined with independently reintegrated boundary work,
the normalized power-balance defect is at most 3.18e-14. But the largest
sampled lower/upper Faraday defects remain **9.33%/1.16%**, and
closed/cap ribbon defects remain **7.17%/2.17%**. Ribbon orders 48 and
72 agree closely. The current repair therefore removes a real defect
without removing the principal induction mismatch. An energy budget
can close while the spatial reconstruction still fails Faraday.

The concise same-trajectory record is
``joint-energy96-radial40-validation.json`` in the audit directory.
It hashes the three matching diagnostic reports and states their
limitations. The trajectory is
``joint-native32-energy96-radial40-continuity.npz``, SHA-256
``e0bf001fd37b645d5b30bf0d694aa121630750cb79de57829631da495ded9ee7``.
**Full acceptance remains false.** The unresolved potential-energy
representation and steady boundary approximation described below are
not fixed by this current-band repair.

There is a direct operator-level counterexample on this new trial.
The same lower-potential direction used in the earlier source-integral
audit has quadratic energy 4.29676e-7 in the corrected cutoff-96 matrix,
versus an independent all-space estimate of 7.01597e-6: a factor of
**16.33**. Its upper scalar trace and currents are zero, so the exact
finite-gap energy adds a nonnegative reflection term; current cross
terms cannot account for this difference. All spatial trial arrays and
the direction hash were checked before making the comparison.
This is one trial direction, not a factor-16 error in the trajectory's
total energy. The source integral still has its documented quadrature
uncertainty (source order 8, observation-refinement change 0.0205%);
the ratio is an estimate, not a certified interval bound.
``joint-energy96-radial40-potential-counterexample.json`` records it.
The complete lower-sheet energy form must be resolved in the actual
boundary basis; another finite energy-balance identity is insufficient.

Rejected cutoff-only control
-----------------------------

The original 3669-coordinate trial has now been re-solved with magnetic
energy cutoff 96, up from 80. This retains all 523 FAC/sheet coordinates,
the boundary laws and their work matrix. Newly added current bands use
the same continuity-Hermite radial reconstruction as the earlier bands;
the refinement no longer requires restarting from the original history.
No coordinate, singularity, load or physical law is modified.

These are actual separate solves, not different evaluations of a fixed
state. Both start in their common steady state. The largest change of
state in the boundary-work norm is 0.02055% at the five saved times.
That small change is not an error bound on spatial derivatives.

.. list-table:: Sampled dynamic defects on the original trial
   :header-rows: 1

   * - Diagnostic
     - Energy cutoff 80
     - Energy cutoff 96
   * - Largest lower-boundary Faraday probe
     - 23.26%
     - 9.33%
   * - Largest upper-boundary Faraday probe
     - 1.238%
     - 1.171%
   * - Largest closed-line ribbon defect
     - 5.789%
     - 7.168%
   * - Largest cap-line ribbon defect
     - 1.740%
     - 2.166%

Boundary percentages normalize the time-vector defect by the sampled
normal-rate norm; ribbon percentages use their recorded electric-field
scale. These are different measures, not percentages of total magnetic
field or uniform bounds. Several lower probes worsen, despite the
improving maximum. The ribbon numbers use order 48; the cutoff-96
closed maximum changes from 7.249% at order 24 to 7.168% at order 48,
so its own integration uncertainty is not zero.

Independent volume integration includes the complete potential/current
field and the lower ball, summing fields before taking products.
At cutoff 96 and radial order 64, it agrees with the assembled energy
within 1.62e-11 relative. Combining its energy derivative with
**independently reintegrated boundary work** gives a largest normalized
budget defect below 4.74e-13 on boundary orders 32 and 48. This verifies
the finite representation's energy accounting, not its omitted magnetic
field. Boundary-source tables remain fixed in this work refinement.
The independent report rejects mixed trajectory hashes or sample times;
an old energy certificate cannot be combined with a new history.

The files are ``joint-native32-energy96-continuity.npz`` and
``joint-energy96-continuity-{boundaries,independent-energy}.json`` in
the audit directory. The history SHA-256 is
``3a801de1bdb2ab4ec16bb977d90d013ac38e3557fbe5c40406b037a22839c5fd``.
This control **does not pass full validation**. In particular, it does
not establish that another increase of the harmonic cutoff will solve
the reconstruction mismatch. It also does not supply the missing energy
assembly or dynamics for the newer steady meshes below.

The fresh current check identifies an additional failure in the added
81--96 band. At gap fraction 0.99999, the reconstructed current's
relative weak-moment defects are 5.89 for the states and 11.73 for their
rates. These are ratios, not percentages. In the retained 1--80 band,
the corresponding largest ratios are 5.87e-5 and 1.16e-4. Independent
source rules of orders 64 and 96 agree within 3.22e-10 over the tested
radii, so simply increasing that diagnostic source quadrature cannot
explain the discrepancy. The large error is in the differentiated
radial-current reconstruction; source errors in its earlier preparation
and radial approximation error still need to be separated. Energy
agreement does not constrain this derivative error. Accordingly, the
80-to-96 comparison is **not an accepted convergent refinement**.

``joint-energy96-original-source-nodes.json`` separates part of this
failure from interpolation. At original radial nodes 0, 16 and 31 of
the added band, fresh source integration gives state/rate discrepancies
of about 1.1e-7/1.2e-7, 5.5e-7/5.9e-7 and 0.148%/0.398%,
respectively. The two fresh source rules agree to 7.06e-10 or better.
At these nodes the interpolant reproduces its stored data: the old
near-upper source data themselves therefore contain error. This does
not prove that correcting them alone will remove the larger
between-node derivative defect. These are smooth harmonic moment
tests, so the discrepancy cannot be dismissed as pointwise Gibbs
ringing at a delta sheet.

Global weak Faraday checks are also incomplete: at cutoff 96 the
degree-1--96 defect norms are 1.742% at the lower boundary and 0.8225%
at the upper boundary. Increasing the work rule from 96 to 112 changes
these vectors by only 3.23e-12 and 2.74e-9 of the respective full
normal-rate norms. Thus their percent-level defects are not explained
by that work quadrature. The lower defect is predominantly transient;
the upper one has a large steady contribution. Correcting a mass matrix
cannot remove a steady residual.

The band reader now permits different radial orders without changing
the physical trial. Each band's continuity interpolation uses its
original nodes before the polynomials are zero-padded into one array.
Padding first would incorrectly reinterpret old data at a new node
set. Both increasing and decreasing band orders have independent
regression coverage. This enables a targeted reconstruction repair;
it is not evidence that the repair has already converged.

Latest nested steady convergence study
---------------------------------------

The nested study now refines both the closed-belt potential mesh and
regional longitude degree. All 523 FAC/sheet coordinates and their
prepared operators remain unchanged. No source smoothing, mode deletion,
shifted singularity or constitutive change enters these refinements.

The independently re-solved meshes give the following
longitude-ring curl measures at closed chart angle 1.3. The measure
is ``radius * norm(curl E) / norm(E)``, **not** relative field error.

.. list-table:: Nested potential meshes, same current representation
   :header-rows: 1

   * - Added knots
     - Regional longitude degree
     - Coordinates
     - Leg 0
     - Leg 1
   * - 0
     - 24
     - 3669
     - 0.64077%
     - 0.83423%
   * - 4
     - 24
     - 4061
     - 0.14938%
     - 0.13875%
   * - 8
     - 24
     - 4453
     - 0.11766%
     - 0.07122%
   * - 8
     - 28
     - 4821
     - 0.06820%
     - 0.06207%
   * - 8
     - 32
     - 5189
     - 0.06563%
     - 0.05914%
   * - 12
     - 32
     - 5709
     - 0.04432%
     - 0.03477%

The last two rows use the direct-field work assembly described below.
Matched old/new assembly controls exist at both spaces; all preceding
rows retain their recorded assembly. The newest states have suffix
``-m32-direct-work``, and their independent reports append ``-checks``.

The successive maximum electric-field changes over the eight sampled
rings shrink from 0.00522% to about 0.000865%. The corresponding sheet
current changes shrink from 0.00493% to about 0.000816%. These are
changes between solutions, not certified continuum error bounds.
The ring archives now retain the actual fields and currents, not only
their residuals. Halving the transverse difference step leaves the
reported ring residuals stable to about 1e-6 relative.

This is evidence of a spatial approximation error, but **not uniform
or complete convergence**. At eight knots and degree 24, about 56% of
leg-0 ``curl(E)*area`` Fourier power lies above that regional cutoff;
mode 25 alone carries about 41%. At degree 32, the fraction above the
new cutoff falls to 0.345% on leg 0 and 0.0187% on leg 1. Additional
transverse knots then improve both rings. Native geographic harmonics
also contribute in this chart: the regional cutoff is not a cutoff of
the complete trial. The successive maximum ring E changes for degrees
24 to 28 to 32 are 1.07e-5 and 2.33e-6 relative, not continuum error bounds.

Fresh Green-source probes at eight knots give largest lower curl
measures 0.08919%, 0.02310% and 0.02536% for longitude degrees 24, 28
and 32 (the last with direct work). At twelve knots this maximum grows
to 0.03251%, despite the
improving ring norms. Individual probes do not converge monotonically.
The largest sampled lower current-continuity defect
remains 5.18e-7 of current/radius. Endpoint mapping stays at about
0.04--0.14%; changing the lower potential mesh alone does not settle
it. Scalar source traces agree across the footprints within 7.3e-9
of radius times gradient RMS; this is not a complete interface check.

The final solve also removes the last inherited **lower current-work
quadrature**. All four lower work blocks are now integrated together.
To retain the upper contribution, old lower work is removed on its
original rule, not the new rule. An independent upper-current
reintegration agrees with the separated upper block to 4.0e-16
relative. The complete-work correction changes the full matrix by
4.93e-14 in Frobenius norm and changes ring E/current by less than
6.6e-9 relative. It barely changes these boundary results;
it is a consistency repair, not the cause of the remaining plateau.
The old difference-of-loads assembly has been removed from the active
driver, along with unused conditional old-load calculations and a
redundant saved reference-state copy.

At eight knots and degree 24, independent order-24 and order-32
reintegration of every retained
lower potential equation gives relative dual-work residuals 3.232e-9
and 3.240e-9. Separate potential/current action discrepancies stay
below 4.1e-9. The scaled symmetric work condition number is 6.62e7;
no numerical direction is removed. A conditional work correction
changes sampled E by at most 2.4e-8 relative, but some curls by a few
percent of their small residual. Thus tiny work residuals should not
be described as equally small derivative-error bounds.

At degree 32, the scaled work condition number grows to 5.34e9. The
dual-work discrepancy is 1.68e-8 on the assembly's identical order-20,
192-longitude rule and 1.69e-8 on order 24 with 256 longitudes. Increasing
quadrature does not remove this floor. The active assembly now forms
the actual potential gradients before their quadratic work, instead of
transforming a rounded raw Gram matrix with cancellation-sensitive
overlap coordinates. This retains all coordinates, Hall cross terms
and equations; no tolerance, shift or discarded mode is introduced.
The direct-work eight-knot re-solve lowers the independently integrated
order-24 discrepancy to 1.27e-9, without changing the trial or rule.
On the IDENTICAL order-20/192 rule it falls from 1.68e-8 to 1.09e-13;
both separate potential/current action errors are below 1.3e-13.
This isolates cancellation in raw quadratic assembly, not an inherent
solver floor. The surviving finer-rule discrepancy measures a different,
quadrature-dependent error. At twelve knots, direct-work order-24
reintegration likewise gives 1.27e-9.
The conditional work correction changes sampled E by at most 1.86e-9
relative, versus about 9.7e-8 before. This is a real assembly repair,
not elimination of the boundary error. The closed angle-1.3 point
errors change from 0.01273%/0.02072% to 0.01034%/0.02536%: one gets
worse as work is evaluated more accurately. The matched controls and
their independent fields remain separately recorded.

**No matching full energy or dynamic trajectory yet exists for these
new meshes.** The finite-energy and dynamic results below belong to
the older named reference. They do not validate these steady states.
The preceding source-solve, spectral-energy, interface and work suite
records **189 passes** in ``direct-work-final-tests.xml``. It includes
large scalar gauges, quadratic aliasing and cancellation-sensitive work.
The older 212/96-test records belong to their preceding source versions.
Ruff and the strict documentation build are separate software checks,
not physical acceptance.

Assembly repairs and historical controls
----------------------------------------

Two preceding repairs remain part of the current assembly: interpolate
the transmission gradient before rotating with the target normal, and
integrate all lower work blocks on one common rule. Subtracting a
differently interpolated old load, or retaining mixed quadratures,
left errors that the solve's own residual could not detect. The final
complete-work repair above also removes inherited current-work error.

The older rotation-only, paired-source and common-work results remain
in the audit README and :ref:`igrf-validation-history`. They are causal
controls, not alternative supported models. The active re-solve driver
now always solves all coupled coordinates. Fixed-FAC corrections belong
only to the independent work diagnostic, which never saves them as a
new equilibrium or trajectory.

Source interpolation, boundary approximation and energy integration
are distinct error sources. Better source interpolation and work
integration have not removed all boundary errors. The energy tests
below address another demonstrated limitation; an old history's energy
certificate must not be reused for a new steady state.

Current energy check, not a new trajectory
--------------------------------------------

The energy diagnostic retains
``joint-native32-energy80-continuity.npz``, SHA256
``bfb50ae60d6f820d6c8969df609c1335c2a08d0d95182162b6a702a5b75d0afb``.
It is **not** one of the newly refined steady solutions. The selected
weak-potential direction has coefficient hash
``afba2d39265d7dfbdf77ef15d09ecf43b98418de639f3fa5964cebff02144811``.
No mode is removed and no correction is installed in its evolution.

This reference still fails independent dynamic checks: its worst sampled
lower/upper normal-Faraday defects are 23.3%/1.24%, and closed/cap ribbon
mismatches are 5.79%/1.74%. Its small finite energy-budget residual does
not resolve these failures. A badly represented allowed energy direction
also invalidates a uniform accuracy claim, but does not by itself prove
the cause of the trajectory's Faraday error. Complete results, tail
bounds and rejected product-quadrature controls are retained in
:ref:`igrf-energy-development-2026-10-19`.

For the actual lower scalar jump :math:`\chi`, set
:math:`K=n\times\nabla_S\chi` in the audit's :math:`\mu_0=1` units.
Its regular-inside, decaying-outside magnetic Gram form is

.. math::

   H_{\infty,ij}=\int_{S_a}h_{ij}(x)\,dS_x,\qquad
   h_{ij}(x)=\frac{1}{8\pi a^3}\int_{S_a}
      [\chi_i(x)-\chi_i(y)][\chi_j(x)-\chi_j(y)]
      \left(d^{-3}+\frac{1}{4d}\right)\,dS_y,\quad d=|x-y|/a.

This is a nonlocal surface-integral density, not local volume energy.
The magnetic energy is :math:`x^T H_\infty x/2`. An equivalent normal
field has spherical-harmonic multiplier
:math:`-\ell(\ell+1)/(a(2\ell+1))` and gives

.. math::

   H_{\infty,ij}=-\int_{S_a}\chi_i b_{r,j}\,dS.

These two integrals must agree over the complete sphere. Their densities
need not agree pointwise or on individual regions; comparing those
regional contributions as if they were equal would be an invalid test.

The normal-field action avoids a field-by-field Gram product at every
source point. The positive scalar-difference density remains an
independent integration check. Source-centred Duffy panels retain every
spline knot and both legs of both charts; no pair is omitted or shifted.
A zero-mean scalar gauge is removed before the final normal pairing.
The normal magnetic flux defect is reported separately, not projected out.

Manufactured tests compare both forms with independent solid-harmonic
energies, including cross terms, radius scaling and scalar gauges.
Their identity does not imply that a finite quadrature is accurate.
Source order, observation order and harmonic field cutoff remain
separate controls. Completed reports retain hashed observation samples,
so longitude subsampling and regional contributions need no new source
integration. The current neighbouring-panel and directional controls
follow below; the preceding development sequence is in the linked record.

Near-footprint source integration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The earlier four probes did not sample the main contributions to the
energy integral. Selecting distinct transverse angles by their weighted
positive density exposes roughly 1% source-order changes in the normal
field near cap angle 0.045. This is not a new boundary condition or
evidence of a different physical solution.

The source rule already resolved a coincident point inside its own
chart. The **neighbouring chart** was only split at its endpoint, even
when the observation lay very close across the footprint. A local
kernel there has scales like
:math:`[(\delta+\xi)^2+\zeta^2]^{-3/2}`, where :math:`\delta` is the
observation/interface separation. Refining a whole smooth panel is
inefficient when that separation is much smaller than its width.
The active quadrature subdivides the neighbouring endpoint panel
geometrically from the actual separation, measured on the IGRF sphere.
It retains all spline knots and uses one rule resolving both legs.
No observation, source, interface, or physical mode is displaced,
smoothed or removed. These subdivisions are integration panels, not
new model coordinates or a physical transition width.

The scalar and gradient Green identities remain independently selectable
in this diagnostic. Extremely close to the footprint, subtracting nearly
equal scalar values with a large common gauge loses precision. Increasing
quadrature order can then worsen the scalar normal field. The existing
gradient identity avoids that scalar subtraction. It is the appropriate
independent check there, not a fitted correction or silent fallback.
The positive scalar-difference density is less sensitive, but still needs
its own convergence test. Whole-sphere energy agreement does not imply
uniform pointwise normal-field accuracy at the interface.

The source evaluator now reuses the same surface Jacobian used for area
weights. Scalar-only evaluation no longer allocates full derivative
arrays. Contracted potentials combine overlapping harmonic coefficients
before synthesis, rather than subtracting large evaluated fields.
An exact cancellation regression retains a small physical field even
when its coordinates are of order :math:`2^{50}`. These changes add no
new model object or constitutive parameter.
The rejected fixed-product-grid comparison is no longer a branch of
the active driver; its archived source and results remain available.

``energy-neighbour-gradient-probes.json`` and
``energy-neighbour-contracted-probes.json`` retain the same diagnostic
direction as the preceding controls. Their probe coordinates are explicit
CLI inputs, so the high-contribution and near-interface checks are
reproducible without editing a driver. The neighbouring-panel whole-sphere
control ``joint-energy80-neighbour-panels-o8-v64.json`` completed all
8,192 observations. Its saved sample hash is
``76e1879a6a7068f36351d5e2c364336822f00200ba109b7d6142d89efc4c513c``.
The observation points, chart labels and physical weights match the
phase-0/64-longitude subsample of the old run. Both controls retain the
same potential coefficient hash and source order 8.

.. list-table:: Matched whole-sphere source-rule comparison
   :header-rows: 1

   * - Source rule
     - Positive density integral
     - Normal-field pairing
     - Relative difference
   * - Original panels
     - 7.020712650e-6
     - 7.060795770e-6
     - 0.57093%
   * - Neighbouring-panel refinement
     - 7.017409851e-6
     - 7.053162747e-6
     - 0.50949%

Thus the correction changes the positive integral by -0.04704% and
the normal pairing by -0.10810%. It resolves a genuine local defect,
but **does not explain most of the global discrepancy**. The normalized
flux defect increases from 1.09e-5 to 1.59e-5, so this is not uniform
improvement of every diagnostic. This motivated the separate observation
refinement below. Agreement of selected source probes cannot substitute
for whole-sphere integration or uniform operator accuracy.

The positive integral is still 32.89 times the retained degree-80
energy of this selected direction. This is evidence against using the
truncated energy unchanged, not a factor-33 error in an actual trajectory
or a new energy correction. Neither value is installed in the evolution.
This whole-sphere run predates the performance/algebraic evaluator
cleanup; its report preserves the actual launch hashes, while the
contracted probe and steady-field replays test the final evaluator.

For the high-contribution cap probe at angle 0.0450235763, longitude
0.6381360078, leg 1, the corrected gradient normal fields at orders
16 and 24 are 0.3366754342 and 0.3366754749: a 1.21e-7 relative change.
The positive densities change by 6.52e-7 relative. The old order-8
normal field was 0.3397520087. At the much closer angle 0.0001080748,
longitude 0, leg 1, the corresponding normal-field change remains
7.45e-5, although density changes by only 2.83e-7. The latter is not a
uniform pointwise convergence certificate. At the high-contribution
probe, the new order-8 rule uses 40,192 source points, versus 149,760
for the original order-24 rule; these are quadrature counts, not a
claimed end-to-end speedup.

Completed observation refinement
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``joint-energy80-neighbour-panels-o16-v64.json`` completed all 16,384
observations with the same history, coefficient vector, source order 8,
64 longitudes and source-quadrature algorithm. Its sample hash is
``243de48d40f45e2408569906eb1d931bac214ff44c1daa981abe8b64dfe7e2a5``.

.. list-table:: Observation refinement at fixed source quadrature
   :header-rows: 1

   * - Order per interval
     - Positive density integral
     - Normal-field pairing
     - Relative difference
     - Normalized flux defect
   * - 8
     - 7.017409851e-6
     - 7.053162747e-6
     - 0.50949%
     - 1.59e-5
   * - 16
     - 7.015969485e-6
     - 7.016081823e-6
     - 0.001601%
     - 2.11e-6

The energy-form discrepancy falls by a factor of 318 and the flux
defect by 7.54. The positive integral changes by -0.02053%, whereas the
normal pairing changes by -0.52573%. This identifies observation
underintegration as the main source of the preceding global mismatch.
The earlier algebraic evaluator cleanup also lies between these runs:
their four common probes change by at most 6.63e-8 relative in normal
field and 1.55e-10 in density. This is not a bitwise-identical evaluator
comparison; launch sources and field replays are retained separately.

The 0.001601% agreement is **not an absolute accuracy certificate**:
source quadrature may contribute shared error, and the positive integral
itself changes by more than that. The refined value is still 32.88 times
the retained degree-80 energy of this one diagnostic direction. It is
not a uniform matrix error, a full potential/FAC energy, or a validation
of the newer steady states. No trajectory has been re-solved with it.

Directional source quadrature
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The remaining source-order error is not uniform in the two integration
directions. A manufactured degree-32 cosine/sine harmonic on the IGRF
sphere has relative normal-field error 2.06e-5 with order 16 in both
directions. Keeping transverse order 16 and increasing only the far-panel
longitude order to 24 reduces that error to 2.48e-7. The singular Duffy
triangles are unchanged. Independent tests check the source rectangle's
area, first moments, logarithmic moments and harmonic field.

``energy-normal-pairing-probes.json`` and
``energy-normal-pairing-longitude24.json`` apply the same control to twelve
points selected from the actual energy and flux integrands. They use the
same history and diagnostic coefficient hash, the gradient normal-field
identity, and an order-24 reference. The largest relative differences are:

.. list-table:: Source integration at twelve targeted IGRF probes
   :header-rows: 1

   * - Transverse / far-longitude order
     - Normal field versus 24 / 24
     - Positive density versus 24 / 24
   * - 16 / 16
     - 2.24e-5
     - 1.38e-6
   * - 16 / 24
     - 3.37e-8
     - 2.04e-9

These are source-integration changes at specified probes, not uniform
error bounds or a new energy matrix. The explicit
``--source-longitude-order`` option changes only quadrature. It adds no
model coordinate, smoothing, physical width or boundary condition.
The whole-sphere observation control above tests a different error.
Its order-8 normal pairing has an absolute-sum/signed-sum ratio of 1.023,
so large cancellation in that final sum does not explain its 0.509% gap
from the positive form.

State-to-scalar coefficient preparation now occurs once per integration,
not on every source panel. This retains the existing cancellation-before-
synthesis calculation. ``closed-local-k12-m32-prepared-coefficients.json``
changes the steady electric field by at most 7.94e-16 relative and sheet
current by 7.52e-16. The cleanup therefore does not account for, or remove,
that trial's remaining physical residuals.
``energy-longitude-sources.tar.gz`` preserves all 81 hashed launch sources
of the directional-quadrature control. A later evaluation-order cleanup
requests gradients before scalar values, reusing Kompe's existing
Legendre table instead of computing it twice. It introduces no cache
or mathematical approximation. Tests include both spherical poles.
The final combined suite has **347 passes** in
``energy-refinement-final-tests.xml``. It covers source quadrature,
potentials, work, currents, volume, sheets, tubes, ribbons and evolution,
including manufactured trajectories. These are software/identity checks,
not a resolved energy matrix or acceptance of a new IGRF trajectory.

Independent potential-tail bound
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The norm-only check now uses both scalar and gradient information.
For the tail above harmonic degree :math:`L`, let
:math:`S_0=\|\chi_>\|_{L^2(S_a)}^2` and
:math:`S_1=\|\nabla_S\chi_>\|_{L^2(S_a)}^2`.
The inequality
:math:`\ell(\ell+1)/(2\ell+1)\leq\sqrt{\ell(\ell+1)}/2`
and Cauchy--Schwarz give

.. math::

   H_\infty(\chi_>,\chi_>)\leq\tfrac12\sqrt{S_0 S_1}.

For zero upper potential trace, multiply this by the conservative
reflection factor :math:`1+(a/R)^{2L+3}`. The code takes the smaller
of this bound and the existing cutoff/gradient bound. No spectral
decay fit, omitted-mode deletion or new energy law enters. Negative
quadrature estimates of squared norms fail explicitly rather than
producing a spurious positive bound from their product.

``observation-norms-combined-bound-verified.json`` repeats the actual norm
integration at orders 8 and 16 with 256 longitudes. At order 16 the
omitted-energy interval estimate is [3.16591e-6, 7.67024e-6], instead
of the previous upper estimate 1.85825e-5. The new upper estimate
changes by 0.086% between these two quadratures. These are estimates
from finite norm/projection quadrature, not certified continuum bounds.
Six targeted tests check independent volume energies and reject negative
norm estimates in ``energy-tail-bound-tests.xml``. The bound is never
substituted for the model's energy matrix.
The replay records the same diagnostic coefficient hash as the source
integrals and reproduces the first combined-bound report exactly.

Crucially, :math:`H_\infty` includes the exterior beyond :math:`R`.
For a lower jump with zero upper scalar trace, the finite gap-plus-ball
energy is recovered by the known positive reflected-potential term
in the boundary-trace derivation in :ref:`igrf-validation-history`.
Mixed potential/current terms and current
self-energy must still be evaluated consistently. Replacing only a
poorly resolved block, or treating a norm bound as model energy, would
not establish that consistency. No such replacement is made here.
Nor can an energy repair remove the remaining steady curl: magnetic
energy multiplies the time derivative and drops out of equilibrium.
Boundary approximation and dynamic energy consistency must both pass.

Complete energy assembly and an active mass discrepancy
--------------------------------------------------------

``trace_energy.magnetic_energy`` now accepts the complete independently
integrated lower-sheet Gram form, rather than requiring its truncation
to the same harmonic degree as the other terms. The new surface-Green
experiment described above uses this capability; it is **not yet a
fully validated IGRF matrix**.

For each real harmonic, write :math:`n_\ell=\int Y_{\ell m}^2\,d\Omega`,
:math:`q_\ell=(a/R)^{2\ell+1}` and
:math:`t_\ell=(a/R)^{\ell+1}`. The exact potential Gram form is

.. math::

   H_{\rm pot}(\chi,U)=H_\infty(\chi)
     +\sum_{\ell m} n_\ell\left[
       -\frac{a\ell(\ell+1)}{2\ell+1}q_\ell\,\chi_{\ell m}^2
       +\ell R(U_{\ell m}-t_\ell\chi_{\ell m})^2
     \right].

Add the particular-current self-energy and twice its potential pairing,
:math:`-\int_{S_a}\chi b_{Jr}\,dS+\int_{S_R}U b_{Jr}\,dS`.
All current-tied liftings must be included in :math:`\chi,U` and
:math:`H_\infty`, not only the independent potentials. The code also
supports mixed/contracted current coordinates explicitly. Independent
volume tests include nonzero-curl particular fields, both boundaries,
the lower ball and off-diagonal cross terms. A full source-integrated
Green example agrees with direct volume integration to 3.28e-8 relative.
No energy shift, eigenvalue clipping or fitted tail is used.

The new ``energy_action_check.py`` tests the weak direction against the
**actual saved ODE rates**, not just against itself. A direct mixed
surface pairing is underintegrated. The exact identity

.. math::

   H_\infty(w,s)
      =-\int_{S_a}(s-p)B_r[w]\,dS-\int_{S_a}wB_r[p]\,dS

for any known harmonic polynomial :math:`p` separates the small
remainder from a smooth, independently integrated term. It is not a
filter and does not require :math:`p` to be an exact projection.

On the same named reference history, observation orders 8 and 16 change
these mixed rate pairings by 0.29--1.38%; smooth integration orders 32
and 40 change them by at most 1.10e-7 relative. The resulting change
in the free-potential mass action is 43--758 times the original
**small tested equation-row action**, not a factor of that size in
total energy or magnetic-field error. This is evidence that the
underrepresented potential energy is active on the trajectory.
Source-order uncertainty and the other omitted current/potential terms
remain unchecked by this isolated replacement; cancellations between
them have not been ruled out. Nothing is substituted into the history.
The report is ``joint-energy80-trajectory-mass-action-refined.json``.

Representation and closure controls through 2026-10-19
------------------------------------------------------

The following controls were moved out of the current specification.
The selected equations, retained reference trajectory and current source-
conforming energy method remain on :ref:`igrf-validation`. Numerical
results below apply only to their named states, representations and rules.

.. _igrf-error-localization:

Where the remaining errors occur
--------------------------------

The following are controlled diagnostics, not full-model acceptance.
They separate three quantities: the steady boundary residual, the
unresolved potential norm, and the condition number of the algebraic
system. Improving one does not establish improvement of the others.

**Steady boundary closure.** ``steady_longitude.py --components``
decomposes the saved steady solution by its current forcing. For each
current family it solves the same conditional lower equation
:math:`D_{pp}x_p=-D_{pc}x_c`, with its current amplitudes held at their
saved values. Their sum reproduces the original lower potential; this
does not substitute a fitted solution or change any FAC. Full Fourier
coefficients and cross terms are recorded, because residuals from
different families can cancel.

In ``steady-joint-native32-closure-families.json``, the added closed FAC
family and its potential response account for most of the closed-region
curl amplitude. At chart angle 0.8, total curl RMS on the two legs is
1.095e-10/1.334e-10; the corresponding added-closed-family RMS is
1.079e-10/1.319e-10, in the same audit units. These are not additive error
fractions. The dominant apex-chart longitude modes are mostly 13--20;
these are not geographic SH orders or magnetic longitude. Earlier fresh
source integrations retain the error, and halving the spatial derivative
step leaves these ring diagnostics stable.

``steady-joint-native32-frequency-families.json`` splits the added
closed family further. At angle 0.8, the longitude-13--20 family gives
curl RMS 1.164e-10/1.305e-10; the extra radial-degree-4--5 family at
longitude orders 0--12 gives only 1.539e-11/1.683e-11. The decomposition
sums to the original curl within 3.1e-7 relative at the closed rings.
This pinpoints the dominant steady response sector, not an error in
the transported FAC itself. Those currents must not be discarded.

A scalar Green-function enrichment provides an independent control:
solve :math:`-\Delta_S\psi=j_r`, then use :math:`\nabla_S\psi` for the
curl-free current and an independent scalar jump for its potential
response. ``closed_green_potential.py`` adds 146 such potential
coordinates without changing FAC amplitudes. At the angle-1.3 rings,
the conditional curl decreases from 0.784%/0.872% to 0.675%/0.651%, but
some smaller residuals increase. This is **not** a full coupled re-solve
or an accepted cure. No load is replaced by an independently interpolated
Cartesian gradient.

**Nested local potential refinement.** The same driver now accepts
``--closed-knots`` and ``--coupled``. It retains the complete old trial
and inserts local B-spline knots in the closed-line scalar potential.
The added load is :math:`K_{\rm new}=n\times\nabla_S\chi_{\rm new}`,
so its surface divergence vanishes. Value and first derivative vanish
at the equator and footprints. FACs, separating-sheet amplitudes,
transmission residues and both boundary laws remain unchanged; the
new potential amplitudes are independent, not tied to the FACs.
These are subdivisions of the existing approximation space, not a
smoothed interface or a new current path.

The following fully coupled steady solves use the same reference
sources and old work block. Each recomputes all new work pairings,
including both nonsymmetric Hall cross blocks. Percentages are the
ring curl measure defined above, on the two closed legs at angle 1.3:

.. list-table:: Local and uniform potential refinement
   :header-rows: 1

   * - Additional scalar coordinates
     - Radial knots in normalized closed-belt coordinate
     - Leg 0
     - Leg 1
   * - 0
     - Original reference
     - 0.784%
     - 0.872%
   * - 196
     - 0.875, 0.9375
     - 0.3927%
     - 0.3543%
   * - 392
     - Previous two, 0.96875, 0.984375
     - 0.1961%
     - 0.1823%
   * - 588
     - Previous four, 0.9921875, 0.99609375
     - 0.1815%
     - 0.1798%
   * - 392
     - Uniform insertion: 0.125, 0.375, 0.625, 0.875
     - 0.4900%
     - 0.4567%

The reports are ``closed-local-k2/k4/k6-coupled-q16.json`` and
``closed-uniform-n8-local-basis-q16.json``. The local four-knot solve
adds 392 coordinates to 3669, rather than increasing every harmonic
cutoff. ``closed-local-k5-coupled-q16.json`` also inserts 0.8125:
its angle-1.3 measures are 0.1944%/0.1682%. None of these sequences
is uniformly pointwise convergent. In particular, the six-knot trial
worsens the smaller angle-0.8 measures from 0.0451%/0.0294% to
0.0612%/0.0461%. Concentrating resolution solely closer to the
footprint therefore does not remove every remaining error.

``closed-local-k4-coupled-q20.json`` repeats the four-knot solve
with 20 rather than 16 Gauss points per knot interval and 192 rather
than 160 longitudes. The ring curl RMS values change by at most
7.28e-8 relative. The coupled algebraic residual is about 8.2e-14,
without regularization, eigenvalue shifts or discarded directions.
This controls the added work quadrature, not errors in the retained
source tables or the complete original work block.

The same report freshly integrates sources at order 32 on a closed
line at angle 1.3, longitude 2.4. The two endpoint curl measures are
0.0759%/0.1682%; the mapped-electric mismatch is 0.0845%. Independent
boundary current-continuity defects, normalized by current over radius,
are 1.32e-6 and 8.35e-7. Ideality is satisfied to roundoff. This is one
line and one fresh source order, not a source-convergence or broad
interface certificate. It confirms that the remaining curl is not
merely an artifact of evaluating the source interpolant.

The implementation integrates work in raw scalar coordinates and
applies the dense saved coordinate maps only afterward. Independent
tests verify the physical gradient, zero endpoint value/slope,
divergence-free added current and completeness of the nested spline
space. Each insertion chooses a shortest-support spline, avoiding
near duplication of old modes without a numerical rank threshold.
The footprint refinements above are unchanged by that choice.
The uniform trial was re-solved after this coordinate improvement:
its ring electric fields differ from the earlier broad-spline control
by at most 5.33e-9 relative. Both span the same nested space.
The focused source, potential, energy and work suite passes 171 tests
in ``local-refinement-tests.xml``; this is not the production simulation
test suite or a full-model acceptance result.

This identifies a genuine lower-potential approximation limitation,
but **not a complete cure**. The next dynamic solve must assemble
the new physical energy, including all potential/current cross terms
and the lower ball, and control its unresolved potential combinations.
Reusing the old energy matrix with these new boundary loads would be
inconsistent. No new dynamic acceptance is inferred from steady curl.

**Source identities and singular quadrature.** The lower particular
current satisfies :math:`K_{\rm cf}=\nabla_S\psi` and, for globally
balanced FACs, :math:`-\Delta_S\psi=j_r`. Its surface curl must vanish
away from the declared singular interfaces. Interpolating its three
Cartesian components independently does not preserve that identity.
The same issue affects a separately interpolated gradient used for the
transmission lifting. These are source-representation errors, distinct
from insufficient freedom in the solved lower potential.

``steady_source_check.py`` holds the four-knot coupled steady solution
fixed and compares the prepared interpolation with fresh Green
integration at identical probes. All currents, both separating sheets,
free potentials and boundary laws are unchanged. It also evaluates
one scalar interpolant, optionally using independently integrated
transverse slopes (Hermite interpolation), and differentiates that
scalar in the physical surface metric. Fourier modes are retained.
No fitted amplitudes, smoothing widths or current caps are introduced.
Scalar agreement across each footprint is checked separately; local
zero curl alone does not certify a distributional interface identity.

The scalar Green function contains
:math:`-\log(1-n\cdot n')/(4\pi)`. On a Duffy triangle its singular
part is :math:`-\log(s)/(2\pi)`. Analytic Legendre moments integrate
this known part, while the remaining kernel uses the ordinary rule.
The observation is not displaced. Only the coincident source leg
receives this correction. The existing inner transmission-potential
calculation uses the same rule; its magnetic field and separately
integrated gradient are unchanged. Reusing old scalar source tables
does not apply this correction retroactively.

Independent tests compare the log weights with an exact rectangle
integral and compare scalar derivatives with direct current kernels.
A radial-degree-5, longitude-order-20 closed FAC test gives relative
gradient errors 0.1395, 0.005170, 5.76e-6 and 9.74e-10 at source orders
16, 24, 32 and 40. The reference current integrals at orders 48 and 64
agree independently. No physical mode is changed or removed. Thus a
well-resolved work integral of an under-integrated source table is
not evidence that the source itself is accurate.

The controls also reject a misleading shortcut. In
``closed-local-k4-source-log24.json``, scalar values integrated at
order 24 are paired with old order-16 current slopes. Although curl
vanishes, the closed angle-1.3 continuity defects worsen to about
0.38%/0.25% of current over radius. In
``closed-local-k4-source-slope24.json``, both values and slopes use
order 24; those defects fall to 3.12e-5/7.50e-5. The latter are ratios,
not percentages, and still require source/interpolation refinement.
At cap angle 0.15, the corresponding scalar-interpolation continuity
defects fall from about 9.9e-4/9.5e-4 without slopes to
3.54e-5/3.21e-5 with consistent slopes. Small curl alone was never an
acceptance criterion.

``closed-local-k4-source-slope32.json`` completes the finer source
comparison, still on the same fixed steady state and 24-by-64 source
grid per region/leg. The scalar CF curl is below 3.4e-11 relative to
current over radius at all eight probes; the old component interpolant
reaches 4.55e-4 there. Using Hermite slopes reduces the two scalar
footprint-jump measures from 9.84e-8/5.50e-8 to 8.47e-9/5.33e-9.
These are jump RMS divided by radius times the full source-grid current
RMS, not pointwise magnetic errors or exact interface agreement.

``closed-local-k4-source-divergence32.json`` supplies the necessary
comparison with the original component interpolation. Total-current
continuity is **not uniformly improved**:

.. list-table:: Off-grid continuity defects (ratios to current/radius)
   :header-rows: 1

   * - Probe (region, angle, leg)
     - Original component interpolation
     - Scalar Hermite interpolation
   * - Closed, 0.8, 0
     - 4.42e-6
     - 6.00e-5
   * - Closed, 1.3, 1
     - 6.12e-4
     - 8.15e-5
   * - Cap, 0.15, 1
     - 8.36e-7
     - 3.22e-5
   * - Cap, 0.4, 0
     - 2.32e-6
     - 5.40e-8

Fresh direct integration reaches at most 1.32e-6 at these eight probes.
That earlier scalar comparison still uses the original component-interpolated
transmission gradient. Its spurious divergence and CF approximation
error can cancel; a small total defect does not validate each part.
The remaining steady electric curl is also not uniformly reduced.
Consequently the compatible scalar path is a controlled candidate,
not an accepted replacement assembly. The verified logarithmic
quadrature repair remains useful independently of that candidate.

Those are frozen-state source controls, **not re-solves**. The remaining
steady electric curl is not eliminated, and improved source evaluation
cannot validate the old evolution matrix or magnetic energy. Any new
candidate must reassemble the matching work and physical energy,
including cross terms, then pass boundary/current/interface/energy
checks on its own trajectory. The direct integral deliberately requires
off-interface probes: a discontinuous current at a separating curve
needs a specified one-sided trace, not an invented single point value.

Paired scalar sources and a conditional re-solve
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``closed-local-k4-paired32.json`` removes the independent component
interpolation from the transmission gradient too. Both source scalars
and their independently integrated gradients use order-32 quadrature.
The transmission resistance factor weights the source inside its Green
integral; it is not multiplied into the evaluated gradient. The
underlying FAC and separating-sheet amplitudes are unchanged.

The separate signed continuity checks reveal a genuine cancellation.
At closed angle 1.3, longitude 2.4, leg 0, the CF continuity defect is
-1.0345e-4 and the old transmission divergence is +1.1521e-4, each
normalized by total current over radius. Their apparently smaller
total is +1.1762e-5. Differentiating the transmission scalar reduces its
spurious divergence to 2.06e-11, exposing rather than fixing the CF
error. At all eight probes the paired transmission divergence is below
5.88e-11 in magnitude. Its two footprint-jump RMS measures are
7.86e-9/5.05e-9 relative to radius times source-grid gradient RMS.
This checks a compatible representation, not exact Poisson recovery.

``closed-local-k4-paired32-conditional.json`` then re-solves the existing
lower free potentials against those paired source loads, holding FACs,
sheets and upper potentials fixed. It does **not** re-solve the current
equations. Both old and new states are checked with the same direct
order-32 Green evaluator, not with the interpolant used for the work.

.. list-table:: Direct lower steady curl before/after the fixed-FAC solve
   :header-rows: 1

   * - Probe (region, angle, leg)
     - Before
     - After
   * - Closed, 0.8, 0
     - 1.3592e-4
     - 6.4513e-5
   * - Closed, 1.3, 0
     - 7.5922e-4
     - 2.8548e-4
   * - Closed, 1.3, 1
     - 1.6823e-3
     - 1.0396e-3
   * - Cap, 0.15, 0
     - 8.2267e-5
     - 1.9172e-4
   * - Cap, 0.15, 1
     - 7.5947e-5
     - 1.0588e-4

These are ratios to electric field over radius, not percentages or
relative field errors. Electric-field changes at the eight probes are
at most 7.20e-6 relative, while derivatives change considerably more.
The result isolates source-reconstruction error as one contribution;
it does not establish a complete repair. The conditional archive has
no complete updated evolution matrix or magnetic energy. It must not
be evolved using the parent history's energy matrix.

``source_work_refinement.py`` also supports a full coupled steady solve
from prepared source **operators**, retaining both Hall cross directions
and the current--current work change.
``closed-local-k4-paired40-coupled.json`` completes that solve with
order-40 sources, still sampled on the 24-by-64 grid. The symmetric
resistance form passes Cholesky without a shift; the full algebraic
residual is 2.18e-15. Independent direct probes confirm a partial,
not uniform, physical improvement: the two closed-angle-1.3 curls
change from 7.5959e-4/1.6827e-3 to 2.8978e-4/1.0435e-3, while the
cap-angle-0.15 curls worsen from 8.2265e-5/7.5947e-5 to
1.8869e-4/1.0475e-4. Direct current-continuity defects are at most
5.18e-7 relative to current/radius at the eight lower probes.
Endpoint mapping remains nonzero. The largest sampled electric-field
change is 1.20e-5 relative. This corroborates the conditional diagnosis
but does not eliminate the steady error. Its updated work matrix has
not been paired with a resolved magnetic energy or evolved.

Longitude sampling is a separately demonstrated limitation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``closed-local-k4-ring128-verified40.json`` samples the same state on
two rings with order-40 source quadrature. Fourier differentiation of
the scalar is compared with the independently integrated Green
gradient contracted with the actual longitude tangent. Subsampling
the same 128-node data gives 32- and 64-node controls. No transverse
interpolation, re-solve, physical-mode deletion or smoothing occurs.

.. list-table:: Relative RMS error in the CF scalar longitude derivative
   :header-rows: 1

   * - Ring (region, angle, leg)
     - 64 samples
     - 128 samples
   * - Closed, 1.3, 0
     - 1.181e-5
     - 2.326e-9
   * - Closed, 1.3, 1
     - 1.056e-7
     - 1.250e-10
   * - Cap, 0.15, 0
     - 6.851e-6
     - 1.301e-10
   * - Cap, 0.15, 1
     - 2.822e-8
     - 7.582e-12

The transmission scalar improves similarly. These are derivative
consistency errors, not steady Faraday residuals or a uniform error
bound. The result identifies longitude aliasing in the source table
without requiring a higher-degree physical FAC space. Finer source
sampling must still be incorporated into the solved work form and
assessed independently; it does not validate the old trajectory.

``closed-local-k4-transverse40.json`` isolates the other sampling axis
using a meridian and its antipode. At the closed-angle-1.3 probe,
24 transverse nodes give relative second-angle-derivative errors of
1.19e-7/2.89e-8 for the CF scalar and below 8.7e-10 for transmission.
Increasing to 48 nodes does not improve these already small errors.
At cap angle 0.15 the CF curvature errors decrease from roughly
1.1e-6 to 1.0e-7; the transmission errors decrease from
1.91e-6/9.48e-6 to 2.02e-7/1.29e-6. These are not a global bound or
a recommendation to refine both axes indiscriminately. They identify
longitude sampling as the larger closed-region limitation and a
smaller, measurable transverse cap error. The reference curvature
comes from differencing independently integrated first derivatives;
its own quadrature/differencing uncertainty limits the interpretation
of the smallest discrepancies.
``source-compatibility-tests.xml`` records 210 passing focused tests;
``source-energy-contract-tests.xml`` records six additional current
embedding, continuity and energy-contract tests. These are CPU audit
tests, not a production NumPy/JAX suite or a full-model certificate.

**Potential energy.** ``joint-energy80-continuity-tail-location.json``
localizes the existing unresolved trial direction. The panels adjoining
the footprints contain 95.83% of its residual scalar variance and 99.26%
of its residual gradient norm. These are locations of local residual
norms, **not a partition of nonlocal magnetic energy**.

The mixed-coordinate trace basis approximately contains a constant
potential. ``joint-energy80-weak-gauge.json`` records a removed residual
mean of -11.8501 and a residual RMS of 7.79e-5. A large scalar mean is
itself harmless: magnetic fields depend on gradients. To test whether
the approximate gauge caused the failure, ``hermite_trace_control.py``
uses value/slope extensions in the same polynomial coordinates as the
regional bubbles. Their exact partition of unity permits analytic
removal of one constant column, without an eigenvalue threshold.
Tests check this identity, physical gradients and shared footprint
derivatives. All FACs, both sheets and load laws remain unchanged.

``steady-hermite-traces.json`` is a complete 3668-coordinate steady
re-solve. Its angle-1.3 curl increases to 1.091%/1.270%. Its complete
cutoff-80 energy is rebuilt in ``hermite-energy80.json``, including all
cross terms and the unchanged current self-energy and lower ball.
The scaled minimum eigenvalue improves from 2.51e-8 to 1.80e-5, yet
``hermite-energy80-tail.json`` finds another allowed direction whose
omitted/retained pure-potential energy is estimated between 617 and
3952. Thus the gauge-only explanation is rejected, and this trial is
**not evolved or promoted**.

Two subspace diagnostics further isolate the representation issue:

* ``hermite-regional-tail.json`` excludes independent native harmonics
  from the diagnostic search, while undoing their coordinate overlap
  subtraction exactly. The raw regional space still has a direction
  with omitted/retained energy between 6.25 and 20.65.
* ``hermite-polynomial-tail.json`` further restricts that diagnostic
  search to the polynomial shapes. Its selected direction has ratios
  0.146--0.247. This does not remove logarithms from any solved model.

These are counterexamples, not certified worst-case bounds on each
space. Their radial order-8/16 quadrature controls give the same
conclusion; low-harmonic leakage is reported separately. The problem
is not just a scalar gauge: increasingly close cancellations between
polynomial, logarithmic and native shapes expose short-scale physical
gradients poorly represented by the magnetic cutoff. Necessary
logarithmic interface behavior must not be deleted to pass the test.
The next energy assembly must resolve those combinations and retain all
current/potential cross terms. This localization does not prove that
the steady boundary error has the same cause, or establish a missing
physical interface condition.

The focused physical-contract suite passes 209 tests in
``trace-localization-tests.xml``; an additional manufactured test checks
that the regional-subspace embedding restores exactly the same scalar
field. Test success does not change the experimental status.

Single-space controls: subtraction alone is not a repair
---------------------------------------------------------

``native_potential_trial.py`` replaces only the independent lower free
potential by one spherical-harmonic space. It retains all 523 current
coordinates, both separating sheets, their tied singular liftings,
588 upper coordinates, both boundary laws and every energy cross term.
The free lower potential's magnetic continuation and energy use the
same harmonics exactly. This differs from the rejected experiment that
truncated physical current loads. It is a changed Galerkin trial, not
a filtered version of an old solution.

The three fully re-solved controls are ``native-only-l32``,
``native-only-l40`` and ``native-only-l48``; ``-dynamic`` identifies their
own trajectories. ``steady_longitude.py`` checks each initial steady
state without using its evolution equation. At closed chart angle 1.3:

.. list-table:: Lower steady curl RMS, normalized by local electric RMS / a
   :header-rows: 1

   * - Free lower potential
     - Total coordinates
     - Leg 0
     - Leg 1
   * - Retained mixed reference
     - 3669
     - 0.784%
     - 0.872%
   * - SH degree 32 only
     - 2199
     - 165.3%
     - 109.7%
   * - SH degree 40 only
     - 2791
     - 175.8%
     - 111.5%
   * - SH degree 48 only
     - 3511
     - 172.6%
     - 110.2%
   * - Raw Hermite regional space only
     - 2580
     - 19.53%
     - 4.146%

These are **curl residuals**, not relative errors in the electric field
itself. Halving the spatial derivative step leaves them unchanged to
the shown precision. SH-only residuals are dominated by low apex-chart
longitude orders, unlike the retained reference's predominantly
order-13--20 closed-FAC response. Thus these deletions introduce new
representation errors; they do not isolate a common erroneous FAC mode.

``regional_potential_trial.py`` provides the complementary control.
It undoes the native-overlap subtraction algebraically before retaining
the complete raw, exactly gauge-free Hermite regional space, including
all logarithms. It does not retain only the high-pass remainders. Its
embedding reproduces the original scalar and gradient evaluations to
relative 2.8e-12 and 3.1e-14 at independent points. It also fails boundary
closure and is **not evolved**.

``native-only-l48-energy.json`` independently integrates total magnetic
fields on that exact SH-only trajectory, including the lower ball and
all cross terms. At cutoff 80 it agrees with assembly within 6.7e-15;
radial orders 48 and 80 agree. Cutoff 64 omits about 0.135% of this
finite energy, not a bound on the tail above 80. The three scaled
minimum energy eigenvalues are 2.46e-5, 2.12e-5 and 1.97e-5. These
algebraic and finite-energy successes coexist with failed boundary
equations and therefore **do not justify adopting a single space**.

The same history's ``native-only-l48-weak.json`` pinpoints the failure
more sharply. Independent integration satisfies the retained lower
degrees 1--48 to at most 9.35e-8 of the full dynamic-rate norm. But
degrees 49--64 and 65--80 give defects of 65.56% and 51.30%; the full
degree-1--80 defect is **83.25%**, versus 1.914% for the retained mixed
reference. Lower quadrature refinement from order 80 to 96 changes
this by only 3.28e-12 of the same rate norm. Both the steady and evolving
parts contribute. Upper weak error is 0.691%, with a 9.08e-8 quadrature
change. Reintegrated total boundary power still closes within 1.3e-15.
Thus the SH-only failure occurs in omitted spatial equations, not an
inaccurate solution of its retained equations or an energy-balance sign.
This identifies the failure of this control, not every cause of the
remaining mixed-reference error.

Even convergence of the magnetic state in its energy norm would not
have caught this. Embed the degree-32 and degree-40 states in the
degree-48 coordinates, retaining identical upper and current columns,
and compare :math:`\sqrt{\delta x^T H_{48}\delta x/(x_{48}^T H_{48}x_{48})}`.
Their maximum differences over the saved times are only 0.0411% and
0.0217%. For nonzero rates after the initial steady instant the maxima
are 0.739% and 0.410%. These finite-band magnetic norms do not control
the stronger boundary-derivative residual. No relative rate comparison
is meaningful at the initial steady state, whose rate is roundoff.

The controlled conclusion is narrower than a full diagnosis: the
existing native and regional functions both contribute useful boundary
structure, while their combinations can remain unresolved magnetically.
Neither a gauge repair nor deletion of either family is a robust fix.
The next representation must preserve this boundary approximation while
resolving its magnetic continuation; no such replacement is accepted
here. No current, interface condition, or constitutive law was removed
to obtain smaller residuals. The focused potential/source/energy suite
passes 130 tests in ``potential-space-tests.xml``.

Matching the free-potential cutoff is not sufficient
----------------------------------------------------

``consistent_potential.py`` tests a narrower consistency repair than
the preceding deletions. It retains all 3669 coordinates, but defines
each free lower potential by its saved degree-80 coefficients, at the
boundary as well as in magnetic continuation. Thus one array determines
its scalar, physical gradient, sheet current, work moments and energy.
The transported FAC and sheet functions, tied singular liftings, upper
potential functions and constitutive laws are unchanged; their amplitudes
are re-solved. In particular,
this is **not** the rejected truncation of physical current loads.

Only lower-free-potential work blocks are rebuilt, retaining both
nonsymmetric Hall cross blocks. Smooth potential/potential work uses
global Gauss--Legendre quadrature; current cross work is split along
the physical interfaces. The original complete cutoff-80 energy stays
unchanged because these are already its free-potential coefficients.
Its current and tied-lifting tail is still not bounded by this test.

``consistent-free80.json`` records the steady solve and
``consistent-free80-dynamic.json`` its own initially steady trajectory.
``consistent-free80-rings.json`` independently differentiates the
boundary law. At closed chart angle 1.3, the normalized curl residual
is **97.86%/64.52%**, versus 0.784%/0.872% for the retained reference.
Halving the derivative step leaves this unchanged. Dominant longitude
orders are now 0--7, rather than the reference's higher-order response.
This candidate is therefore **rejected as a replacement**, not promoted
merely because its algebraic equations solve accurately.

``consistent-free80-families.json`` attributes the changed steady
residual by current forcing, with the same conditional solves used for
the reference. The original FAC family now dominates, with substantial
cancellation against the added cap response. At angle 1.3 its curl RMS
is 1.119e-7/7.603e-8, versus total 8.505e-8/6.180e-8. The added closed
longitude-13--20 family contributes only 1.462e-9/2.328e-9. These are
not additive fractions. This substitution introduces a different error
from the reference's high-longitude closed response; it does not remove
an erroneous physical current family.

``consistent-free80-energy.json`` independently integrates the total
field and its rate, including every cross term and the lower ball, on
that same new trajectory. Cutoff-80 energy agrees with assembly within
6.7e-15; radial orders 48/80 agree. Cutoff 64 omits about 0.135% of the
finite cutoff-80 energy; this is not a bound above degree 80.
Even the change in state from the reference, measured by
:math:`\sqrt{\delta x^T H\delta x/(x_{\rm ref}^T Hx_{\rm ref})}`
with their common finite energy matrix, is at most 0.0119%. Neither
small magnetic-state changes nor an accurate energy identity controls
the electric-curl residual.

``consistent-free80-weak.json`` checks this same trajectory, SHA256
``abef8cbdb02aab507cd3ecbc04332261b42cd3d19efbee66dbbf96943def0dd3``,
with independent boundary quadrature orders 80/96. The lower retained
free-potential work residual is 8.54e-10 in the dual work norm, and
total boundary power closes within 3.5e-15. Thus the observed failure
is not an inaccurate quadrature of the retained equations.

There is a useful **partial** improvement: lower weak Faraday error
over degrees 1--80 falls from 1.914% to **0.3724%**, with quadrature
change 3.28e-12 of the dynamic-rate norm. Its steady and transient
contributions are 0.2302% and 0.1966%, with their cross term retained.
Upper weak error is 0.6935%, with quadrature change 8.97e-8. Making the
free potential consistent improves the within-band equation, while
the independent pointwise curls worsen. The weak check does not bound
harmonics above 80 or provide a uniform spatial-error bound. Neither
the improvement nor the energy budget validates this replacement.
No new full current/interface validation is claimed for this failed
candidate; unchanged source functions do not validate new amplitudes.

This comparison rules out merely forcing every boundary use through
the existing magnetic cutoff. It does not establish a missing physical
condition or prove that all reference errors have one cause. A useful
repair still has to preserve interface-resolved boundary functions
while resolving their nonlocal magnetic continuation and cross terms.
The explicit harmonic trial and its dual are checked by manufactured
Cartesian scalar fields and the focused 132-test suite in
``consistent-free-potential-tests.xml``.

Joint refinement with unchanged FAC and sheet contracts
-------------------------------------------------------

``steady-joint-closed-p5-m20.json`` extends the closed FAC radial degree
from 3 to 5 at fixed apex-longitude order 20. This adds 82 independent
current coordinates, preserving every old mode, the cap currents and
both sheets. ``steady-joint-native32.json`` then adds 464 ordinary lower
spherical harmonics, extending native degree 24 to 32. Regional scalar
potentials and their original overlap subtraction remain unchanged.
Both extensions reproduce the retained boundary-work blocks exactly and
evaluate both nonsymmetric Hall cross pairings. No residual is used to
construct a load or alter a solution.

The steady ring tests give an important warning. At closed-line chart
angle 1.3, the endpoint-mapping RMS decreases from 0.660% to 0.152% after
the current refinement, but lower electric-curl RMS increases from
0.473%/0.318% to 1.027%/1.180% on the two legs. Adding native degree 32
reduces the latter to 0.784%/0.872%, still worse than the starting trial.
These are ring norms normalized by the local electric scale, not global
surface-area norms. Fresh source integration at orders 24 and 32 retains
the large curl at the tested closed-line point; quadrature refinement
does not explain it away. The steady closure is **not fixed**.

The complete new evolution is ``joint-native32-energy64.npz``, SHA256
``e3ed7d16501a757ff6e5115131f2ca8d510223030725455d8ecc5e6d551c94fb``.
It evolves 3669 coordinates from its own steady state, with the same
smooth drive and physical loads as the preceding 3123-coordinate solve.
The energy preparation reuses 441 identical current columns bit for bit
and integrates only the 82 added ones. This is reuse of identical
integrals, not substitution of another current representation.

Independent checks on this exact trajectory report:

* Lower degree-1--64 weak Faraday: **1.421%**, versus 1.753% previously.
  The rate norm changes by only about 0.0011%, so this improvement is
  not an artifact of a larger denominator. The newly retained degrees
  25--32 have a residual of 4.37e-7 of the full dynamic-rate norm; most
  remaining error is still outside the native potential test space.
  Lower diagnostic quadrature order 64 to 80 changes the full residual
  by only 3.40e-12 of that norm.
* Upper weak Faraday remains **0.591%**. Its order-64-to-80 diagnostic
  change is 2.42e-6 of the dynamic-rate norm.
* Worst sampled lower/upper normal Faraday: **9.06%/1.36%**. Some lower
  probes worsen even though the maximum and weak norm improve.
* Worst sampled closed/cap ribbon mismatch: **6.12%/0.857%**. Ribbon
  quadrature is separately checked at orders 48 and 72.
* Fresh volume/sheet current moments: radial-interpolation defect at
  most 5.78e-6, CF Ampere derivative defect 6.21e-5 and source-order
  80-to-96 change 5.09e-8. These test finite harmonic moments, not the
  pointwise curl of a smoothed delta sheet.
* Independent integration of the total field, including the lower
  ball and all potential/current cross terms, agrees with assembled
  energy to 5.71e-15 at degree 64 and radial order 64. The energy change
  from cutoff 48 to 64 is at most 0.226%; this is **not** an omitted-tail
  bound or a uniform operator-error bound.

The scaled minimum energy eigenvalue is 6.02e-10, above the roundoff
threshold 7.29e-12, with no discarded coordinates. This numerical rank
check does not establish physical resolution of every small-energy
direction. Further blind enrichment is not justified by these results.
The unresolved task is a representation that converges the physical
boundary derivatives, magnetic continuation and energy together, not a
new interface law inferred solely from a stalled finite-space residual.

Energy-band refinement and the source-quadrature audit
------------------------------------------------------

``joint-native32-energy80.npz``, SHA256
``34b7d30fe403fc9fe219ddd9bf4832a388d791bceafa6e99e4734be22794e476``,
adds the complete degree-65--80 energy form to the degree-64 assembly.
``trace_energy_band.py`` integrates the unchanged FACs and sheets and
all potential/current cross terms, including the regular lower ball.
Orthogonality permits independent bands; there is no diagonal penalty,
current filter or discarded mode. ``refine_energy.py`` re-solves with
the same ``D`` and ``f`` arrays and the same steady initialization.

On that exact new history:

* ``joint-energy80-full-energy.json`` independently sums the physical
  potential and particular fields before integrating their products.
  Agreement with assembled energy is within 7.2e-15 relative at cutoff
  80. Radial orders 48 and 80 agree. The degree-65--80 energy increment
  is about 0.135%; it does not bound the omitted tail.
* ``joint-energy80-weak.json`` gives lower weak residuals of 0.612%
  in degrees 1--64 and 1.914% in degrees 1--80. These are normalized
  by the new history's full degree-80 dynamic-rate norm. Upper values
  are 0.590% and 0.712%. The newly observed high band must not be
  omitted when reporting the apparent low-band improvement.
* ``joint-energy80-boundaries.json`` gives worst sampled lower/upper
  Faraday errors of 23.3%/1.24%, and closed/cap ribbon mismatches of
  5.79%/1.74%, at cutoff 80. The old degree-64 history gave respectively
  9.06%/1.36% and 6.12%/0.857%. Thus convergence is not uniform.
* The weak check separates, but does not subtract from acceptance,
  the instantaneous steady solution and the evolving remainder. In
  degrees 1--80, the lower steady contribution is 0.121% and the
  evolving contribution is 1.912% of the full rate norm. At the upper
  boundary they are 0.672% and 0.113%. Their cross term remains in
  the total residual. Thus the lower dynamic error cannot be explained
  simply as an inherited steady curl; the upper error is predominantly
  steady on these probes.
* ``joint-energy80-interfaces.json`` approaches the same interfaces
  with source orders 32, 48 and 64. At the closest lower samples the
  difference is at most 2.05e-5 of the electric norm, but its source-
  order change is 1.87e-5: that limit is unresolved. Upper differences
  decrease to 0.0224%, with a 7.57e-6 source-order change. No finite
  missing jump is demonstrated. A finer-distance attempt explicitly
  failed the source quadrature's precision check; it is not a pass.
* ``joint-energy80-potential-tail.json`` still finds a lower-potential
  direction with omitted energy between 14.84 and 87.09 times its
  retained energy, versus 173,322--715,025 in the preceding diagnostic.
  These are separately selected weak directions, not a fixed-vector
  convergence ratio. The sampled lower-potential rate component has
  an estimated tail norm at most 0.246% of the full retained rate norm.
  Neither number is a bound for the complete field with FAC cross terms.

The steady problem is independent of magnetic energy. The additional
``joint-native32-steady-potential-tests.json`` reintegrates every retained
free-potential work equation. At lower quadrature orders 32 and 48,
its relative dual work norm is 3.17e-9 and 3.18e-9. The upper order-48
value is 5.15e-12. The norm uses the symmetric work metric and is
invariant under coordinate rescaling. Hence the visible lower steady
curl is not explained by underintegration of these retained potential
equations. Unretained tests, current representation and interface
completeness remain separate questions; this does not certify all FAC
work equations or the continuum boundary problem.

The current follow-up is important. ``joint-energy80-currents.json``
reports a finite-band CF Ampere defect as large as 0.171%. Checking
the original radial nodes with fresh order-128 source integration
(``joint-energy80-radial-nodes.json``) finds a 0.142% moment discrepancy
at the node nearest the upper sphere. Consequently, simply increasing
the harmonic energy cutoff is not a sound convergence strategy.

Two source-integration corrections now have independent tests:

* For closed lines, evaluate the small apex distances directly:
  :math:`\sqrt{u-r}=\sqrt{R-r}\,s` and
  :math:`\sqrt{R-u}=\sqrt{(R-r)(1-s^2)}`. Subtracting almost equal
  stored radii could instead produce a zero interval at an interior
  quadrature node and divide by zero. The factored formula changes
  neither the source nor its location.
* For cap lines, separate the grazing and ordinary angular scales in
  the quadrature, and integrate the known leading grazing kernel
  analytically. A single global sinh rule concentrated nodes near
  grazing while aliasing high-degree variation farther away. With
  :math:`t=\sqrt{R-r}`, the denominator is locally proportional to
  :math:`\sqrt{R a^2+t^2}`. Its logarithmic coefficient is evaluated
  on the actual grazing curve. Subtracting that kernel and adding its
  exact integral preserves the complete physical source domain.
  The two integration panels are not a current cutoff or smoothing
  width. Tests check a constant-alpha dipole, degree-80 moments,
  the independent logarithmic limit, and finite source intervals
  at :math:`R-r=10^{-10}` in reference-radius units.

The radius chart has an additional roundoff repair. Its closed-curve
quadratic coefficient is evaluated directly as
:math:`(R-a)\sin^2\vartheta`, not by subtracting the rounded apex and
inner radii. On a cap, with :math:`g=\sqrt R\sin\vartheta` and
:math:`h=\sqrt{R-a\cos^2\vartheta}`, the linear coefficient is
:math:`2(R-a)g/(g+h)`, algebraically identical to the previous
subtraction of two almost equal quantities. Independent small-angle
tests reproduced a spurious zero derivative in the old expression
and check the nonzero analytic limits of the factored one. No epsilon
or geometric displacement enters. This is the radius **along the
traced curve**, not a radial conducting field line. It does not by
itself explain the much larger resolved-scale energy quadrature error.

Boundary and shell geometry evaluation also contracts a shared
fraction coordinate before evaluating the angular polynomial. Mixed
volume points retain the full tensor contraction. Equivalence tests
include every Jacobian component and empty batches; no separately
fitted boundary geometry or new cache is introduced.

The first Hermite control, ``joint-energy80-continuity-control.json``,
used the old source preparation and showed only modest improvement.
That unsuccessful energy-update path was removed. Repeating the control
with accurately integrated source moments changes the conclusion:
``joint-energy80-panels-continuity-control.json`` reduces the independent
CF Ampere defects at gap fractions 0.45 and 0.97 from 1.29e-4/3.76e-4
to 1.15e-9/1.50e-8. The radial-current value defects fall to about
4.5e-10. These are off-grid probes of the actual transported currents,
not values used to construct the interpolant. This explains why the
earlier control failed: its derivative data were themselves inaccurate.

Continuity-compatible radial energy
-----------------------------------

The independently integrated radial and curl-free current moments obey

.. math::

   r\frac{d j_r}{dr}+2j_r=l(l+1)j_{cf}.

Thus the existing 32 radial source samples supply both values and
derivatives of :math:`j_r`. Hermite interpolation uses those data rather
than differentiating a value-only polynomial. It adds no FAC coordinate,
sheet, fitted residual or source quadrature. The DF current moments are
unchanged; their interpolation must still be checked independently.
Agreement at the original radial nodes is not by itself an independent
derivative check, which is why the off-grid probes above matter.

Only the toroidal magnetic coefficient
:math:`b_{df}=-rj_r/[l(l+1)]` changes. Its angular inner product with any
potential or poloidal field is zero. The complete energy change in the
benchmark's units is consequently

.. math::

   \Delta H_{ij}=\sum_{lm}\frac{\|Y_{lm}\|^2}{l(l+1)}
   \int_a^R r^4\left(
      j^{new}_{r,i}j^{new}_{r,j}-j^{old}_{r,i}j^{old}_{r,j}
   \right)\,dr.

This is the difference of two physical Gram forms, not a positive
penalty. It can have either sign. All potential/current pairings and
the regular lower-ball energy remain unchanged for this specific
toroidal correction, not because cross terms were omitted.
``refine_radial_energy.py`` evaluates the polynomial integral exactly
up to roundoff, re-solves with unchanged boundary work and records the
radial representation in the trajectory. The field reader applies the
same representation to every later energy, current and boundary check.
An independent test integrates the complete fields, including arbitrary
potential contributions and the lower ball, and verifies this formula.

Fresh-source check of steady lower-boundary closure
---------------------------------------------------

``joint-energy80-continuity-steady-sources.json`` holds the saved steady
coefficients and analytic potential gradients fixed, including the
footprint lifting, all FACs and both separating sheets. It compares
the prepared lower source interpolant with freshly integrated source
order 32 at the same off-grid fourth-order curl stencils. No refit,
energy change or residual subtraction is involved. There are four
sampled field lines, with both lower footpoints on each.

At the largest sampled steady error (closed chart angle 1.3, longitude
2.4, leg 0), the prepared and direct curls are respectively
4.481e-10 and 4.815e-10 in the audit's units. The direct curl is
**0.5974% of the local electric-field-over-radius scale**, while the
interpolation change is only **0.04147% of that same scale**. Thus fresh
source integration does not remove this error; it slightly increases
it. Some smaller individual residuals change appreciably, so source
interpolation is not globally negligible either. The independent direct
current-continuity defect is at most 1.32e-6 of its local current-over-
radius scale on these probes.

These are steady local curls, **not** the dynamic normal-Faraday errors
normalized by magnetic rate elsewhere on this page. They do not cover
the upper boundary, interface limits or all FAC work equations. Together
with the then-retained-potential work check, they showed that replacing
only the source interpolant was not a demonstrated repair. The later
independent work checks above expose sensitivity and an incorrect old-load
subtraction, so small work errors must not be dismissed as irrelevant.
These results do not prove that the physical
continuum problem is inconsistent or identify a missing interface law.
The remaining steady trial/test-space closure must be resolved
independently of the magnetic energy repair before a new trajectory can
serve as the requested combined validation.

An unresolved direction despite positive magnetic energy
---------------------------------------------------------

``trace_potential_tail.py`` now tests omitted energy independently of
the retained matrix's numerical rank. It uses the unchanged lower free
potential :math:`\chi=\psi_{gap}(a)-\psi_{ball}(a)`, with zero upper
scalar trace. For a degree :math:`l` harmonic, its complete gap-plus-ball
squared field norm is :math:`\int\chi T\chi\,dS`, where

.. math::

   T_l=\frac{l(l+1)}{a(2l+1)}
      \left[1+\frac{l}{l+1}\left(\frac aR\right)^{2l+1}\right].

The common physical energy prefactor is omitted from these norm ratios.
Let :math:`\chi_>` be the part above cutoff :math:`L`, with the constant
gauge and retained harmonics removed. Parseval gives

.. math::

   \frac{(L+1)(L+2)}{a(2L+3)}\|\chi_>\|_{L^2(S_a)}^2
   \;\leq\;\|b[\chi_>]\|_{L^2(gap+ball)}^2
   \;\leq\;
   \frac{a}{2L+3}\left[1+\left(\frac aR\right)^{2L+3}\right]
   \|\nabla_S\chi_>\|_{L^2(S_a)}^2.

These bounds require neither a guessed spectral slope nor a larger
harmonic cutoff. The diagnostic integrates the actual analytic scalar
and gradient, subtracts measured retained-mode projection errors, and
refines the quadrature. Manufactured solid harmonics verify the bounds
against independent radial volume integration, including the lower ball.
They bound this **one potential component**, not the total field's
omitted energy with FAC and potential cross terms.

``joint-native32-potential-tail.json`` examines the same trajectory hash
as above. It also constructs a diagnostic direction by cancelling the
native harmonics exactly and taking the smallest diagonally scaled
eigenvector of the remaining regional potential energy. This is not a
new physical mode, an evolved state, a filter or a change to the solve.
For this allowed combination, the omitted energy above degree 64 is
between **173,322 and 715,025 times its retained energy**. Changing
radial quadrature order 32 to 48 changes these ratios by less than
5e-9 relative. Thus the positive finite-cutoff matrix is demonstrably
not a uniformly accurate energy representation of its trial space.
Coordinate rescaling cannot repair this physical norm discrepancy.
The separate ``joint-native32-potential-tail-refined.json`` control
increases longitude sampling from 192 to 256 at radial order 48;
the energy estimates change by less than 3e-12 relative. The diagnostic
does not obtain its large ratio by dividing by an unresolved quadrature
difference.

This worst-case direction must not be confused with the actual solution.
For the saved rates, the lower free-potential tail energy is at most
2.72e-6 of that component's retained energy. Relative to the **full**
retained rate-field norm, the omitted component is at most 0.414% at
the sampled times. This is a component-error norm, not a total-error
bound: other omitted components can reinforce or cancel it. It is also
not a pointwise normal-field or electric-curl bound. Consequently, this
finding identifies a real mass-matrix approximation weakness, but does
not establish it as the sole cause of the observed local Faraday errors.
Nor can it explain steady closure errors, since the steady solve uses
the boundary-work matrix and not magnetic energy.

The next correction must resolve physical energy on the retained trial
space and distinguish that from current-field and boundary-derivative
errors. Simply adding native modes, filtering small eigenvalues, using
an energy bound as an added penalty, or changing physical current traces
to match the cutoff is not justified. No such correction is applied by
this diagnostic; **there is no new accepted trajectory**.

An energy percentage is not a field-error percentage
---------------------------------------------------------

``joint-native32-energy-rate-checks.json`` adds the independent quantity
:math:`\int|\dot b|^2\,dV`, including the lower ball, to the same-history
energy audit. It must not be confused with
:math:`\dot U=\int b\cdot\dot b\,dV` (with the common physical prefactor).
The independent rate norm agrees with :math:`\dot x^T H\dot x` to
3.9e-15 relative at the assembled cutoff. A manufactured test covers a
field with tiny high-degree amplitude but a large high-degree rate.

The degree-49--64 band contains up to 0.240% of the squared magnetic-rate
norm. Because different harmonic degrees are orthogonal in the complete
gap-plus-ball volume norm, the field norm of this band is its square
root: **4.90% of the retained rate norm**, not 0.240%. Likewise, the
0.226% magnetic-energy increment corresponds to 4.75% in magnetic-field
norm. These are measured finite-band contributions, not estimates or
bounds on the uncomputed tail above degree 64. Small energy percentages
therefore cannot justify a sub-percent field-reconstruction claim.

``joint-native32-direct-normal.json`` also replaces only the lower free
potential's normal rate by direct, singularity-subtracted surface
integration, keeping the solved amplitudes, current field, upper regular
correction and electric law fixed. This exposes a maximum lower Faraday
defect of **18.67%**, versus 9.06% in the retained magnetic continuation.
Changing the direct quadrature from order 12 to 20 changes these normal
rates by at most 1.36e-5 of the corresponding dynamic-rate norm. Thus
improving this evaluator alone is not a closure correction: the physical
continuation and the evolution must converge together. The direct check
does not itself refine current reconstruction or reassemble energy.

Interface refinement on the new trajectory
------------------------------------------

``joint-native32-interface-refined.json`` repeats the total-field
interface checks at chart longitude 0.7, with source orders 32, 48 and
64 and successively halved approach angles. It retains the actual
currents, sheets, transmission potentials and forcing of the new history.
No one-sided field is fitted or extrapolated.

At the upper curve, maximum finite-distance differences fall from
0.1513% to 0.0804%, 0.0425% and 0.0224%. The corresponding physical
separations are 184, 92, 46 and 23 km. At the closest pair, the
order-48-to-64 change is 0.000827% of the electric norm. These observations
support approach to a common trace, not a finite missing jump.

The lower probes reach 9--11 m separation. The largest closest-pair
difference is 2.28e-5 of the electric norm, but its quadrature change is
1.98e-5. The lower limit is therefore still **quadrature-limited**; a
small unresolved difference is not a proof of exact transmission.
These checks do not justify adding an interface condition or changing
the physical load. They also do not establish volume Faraday from the
still-inaccurate boundary seed. The local, weak, ribbon, current, full
energy, rate-norm, direct-normal and interface reports all identify the
same trajectory hash quoted above.

Steady closure is not the whole dynamic discrepancy
----------------------------------------------------

``coordinated24-steady-transient-weak.json`` separates the two on the
same source-conforming trajectory, without altering its fields or rate.
For the fixed linear loads in this benchmark, let :math:`x_s=x(0)` and
:math:`d(t)` be the drive amplitude, with :math:`d(0)=1`. Then

.. math::

   E(t)=d(t)E_s+E[x(t)-d(t)x_s],
   \qquad
   \dot b_n+\operatorname{curl}_S E
   =d(t)\operatorname{curl}_S E_s
    +\left(\dot b_n+\operatorname{curl}_S E[x(t)-d(t)x_s]\right).

The total residual remains the acceptance diagnostic. This decomposition
is **not** subtraction of an inconvenient error from the solution.
The report includes the cross term between the two contributions; their
norms must not be added as if the contributions were orthogonal.

In the degree-1--64 norm, normalized by the unchanged dynamic normal
rate, the lower total defect is 1.753%, its steady contribution 0.0562%,
and its remaining dynamic contribution 1.747%. The corresponding upper
values are 0.5907%, 0.5606% and 0.1172%. Thus improving steady closure
is important for the upper boundary, but cannot by itself remove the
dominant lower dynamic error. This uses the order-80 rule already
compared with order 64 in the preceding weak-quadrature check.

``coordinated24-source-interfaces.json`` also evaluates the total electric
field on this exact history, including the transported FAC, both sheets,
their transmission potentials and the drive. At a stationary interface,
a square-integrable magnetic rate cannot balance a delta surface term in
:math:`\operatorname{curl}E`; hence the electric component along each
boundary interface must have matching one-sided limits. Logarithmic
magnetic singularities are not excluded by this statement. It is a
necessary boundary condition, not an additional fitted load law.

At both tested upper-curve longitudes the finite-distance differences
decrease approximately in proportion to the approach distance. At the
closest pair, separated by about 92 km, their maximum is 0.0803% of the
local electric norm. The source-order 24-to-32 change is at most 0.00281%.
At the lower footprints, the closest pairs are 142--176 m apart; their
maximum difference is 0.00664%, but source-order changes reach 0.00946%.
These lower limits are therefore **not quadrature-converged**. No finite
jump has been established by these checks, and no new interface law is
introduced on that basis. The checks do not prove the full volume
transmission/reconstruction statement.

Matching matrices is not sufficient physical consistency
---------------------------------------------------------

``matched-boundary-summary.json`` joins independent reports from the
new ``coordinated24-matched64.npz`` trajectory. It uses the same 3123
coordinates, degree-64 magnetic reconstruction, geometry, conductances
and impedance. Only the boundary work is rebuilt from the retained
magnetic field's actual traces. It starts from its own steady state
and is genuinely re-solved; no old trajectory's validation is reused.

The complete-field energy, including the lower ball and every cross
term, agrees with the assembled energy to 8.2e-15 relative. Fresh
current moments agree under source-quadrature refinement to 5.4e-8;
the radial interpolant and its Ampere derivative have defects of
6.1e-6 and 6.1e-5, respectively. These successful finite-representation
checks coexist with failed physical equations:

* Lower weak Faraday, tested through degree 64, is **115.8%** of the
  dynamic normal-rate norm. Its quadrature change from order 80 to 96
  is only 1.7e-7 of that norm. This is not just a pointwise sheet artifact.
* Cap ribbon mismatch reaches **87.6%**. The closed-line maximum is
  8.11%, so one improved diagnostic must not hide the others.
* Upper high-degree weak-curl quadrature is itself unresolved at these
  orders. It is not evidence of convergence, in either direction.
* Refined boundary-work balance is 6.6e-7, despite the failed Faraday
  checks. Algebraic energy balance is therefore not an acceptance test
  for the physical model.

There is an explicit mathematical reason to reject this shortcut.
On each smooth part of the gap, integration by parts gives

.. math::

   \int_\Omega v\cdot\dot b\,dV
   +\int_\Omega E\cdot(\nabla\times v)\,dV
   +\int_{\partial\Omega}n\cdot(E\times v)\,dA=0.

For physical current-conforming tests,
:math:`\nabla\times v=\mu_0\alpha_v B_0`, so ideality eliminates the
volume term. Explicit sheets still require their interface terms and
traces. A smooth harmonic projection of such a field need not retain
this alignment. Using its traces consistently in both ``H`` and ``D``
does **not** justify dropping the volume term.

This is not only a singular-sheet argument. The independent smooth
dipole test uses :math:`\alpha=\sin^2\theta/r`, constant along dipole
lines. Its current has degrees 1 and 3. Keeping only degree 1 preserves
those retained moments but changes the current direction; an ideal
electric field then does nonzero work on the truncated current.
``test_current_harmonic_truncation_does_not_preserve_ideality`` checks
this analytically known counterexample.

It would therefore be incorrect to infer that the original boundary
work was wrong merely because its source traces are untruncated while
energy uses a harmonic cutoff. In the original formulation that cutoff
is **energy quadrature for a current-conforming field**, not permission
to replace the field's physical currents. The rejected control changes
that distinction. No replacement is made in the production model or
the original source-trace solve.

The additional off-interface diagnostic separates geometry from
projection: transported source currents agree with :math:`\alpha B_0`
within 5.6e-7 at the tested points, whereas their partial harmonic sums
can differ strongly. Pointwise differentiation of a partial sum of a
delta sheet is not generally a convergent physical-current observable.
Acceptance must use weak or finite-area currents with the explicit
sheets, not demand a smooth pointwise current at a singular interface.

**Remaining requirement:** retain the current-conforming singular
fields explicitly, evaluate the regular remainder with a controlled
representation, and converge their complete energy/cross terms together
with boundary and ribbon observables on re-solved histories. The
existing direct source machinery provides a route to this; this control
does not complete that work or prove that it cures every original
residual. The original steady closure and omitted potential/FAC test
moments must also converge; improving a volume energy integral alone
cannot repair a steady boundary defect. No volume-work correction is
fitted to hide a discrepancy.

Current evidence and remaining decision
---------------------------------------

The latest same-trajectory report is ``lower-native24-summary.json``.
Increasing native lower potential degree from 16 to 24 reduces the
direct closed-region Faraday errors from **4.17%, 8.41%** to
**2.06%, 5.24%**. The cap error remains **8.99%**. The measured SH1--48
defect falls from 2.29% to **1.71%**; the retained SH1--24 moments are
much smaller. Direct normal-field integration is independently checked
and much more accurate than these discrepancies.

Every boundary, ribbon, finite-area current, interface and energy report
refers to this same saved trajectory. Endpoint induction still reaches
**1.71%**, and a mismatch is present already in the steady state. A
separate global check of :math:`\operatorname{div}_S K+j_r=0`, including
distributional sheet endpoints, gives relative errors 4.47e-6 for the
state and 2.53e-5 for its rate in SH1--48. Finite-area Ampere errors
remain below 3.09e-6/2.64e-5. Neither current check establishes the
electric-field equations. Energy-cutoff increments remain about 0.44%
and 0.45%; they are not bounds on the omitted tail.

Upper projection quadrature was already stable under refinement.
Reintegrating **every** lower-work pairing on a finer rule in this
exact new space changes state/rate energy norms by only 3.44e-8/3.92e-7.
The preceding matrix is first reproduced to 2.93e-15. Thus a larger
ordinary work rule does not cure the percent-level boundary mismatch.
However, a higher-order regional weak diagnostic is not stable: its
relative defect reaches 1.43%. This prompted a geometric audit, rather
than treating more quadrature points as automatic evidence of accuracy.

Geometry defect found and corrected
------------------------------------

The preceding histories use an unconstrained polynomial field-line
chart. Near the lower separating footprint it has a small but nonzero
angle derivative where that derivative must vanish. The cap chart
actually reverses orientation at several sampled longitudes as its
angle approaches zero. Good point positions alone did not detect this.

The exact coordinate relation supplies a correction without changing
physics. Let :math:`f` run from the upper sphere/apex to the ionosphere.
At the separator, :math:`u_\gamma=0`, and the chosen radius coordinate
gives

.. math::

   X_\gamma=\sqrt{R/(R-a)}(1-f)X_f
   \quad\text{on the cap},\qquad
   X_\gamma=0\quad\text{on the closed side}.

In particular both lower-footprint angle derivatives vanish. Hermite
interpolation now preserves this identity **and every traced node**.
The cap's polar longitudes also meet at a common point instead of a
small artificial ring. Positions and derivatives come from one
interpolant; no Jacobian is patched independently, and no field-line
position or singularity is shifted. Tracing accuracy is tightened for
derivative-sensitive checks. Cartesian-to-spherical conversion now
uses ``atan2`` so that near-polar transverse position is not lost to
``acos`` rounding.

The corrected chart has no orientation reversals in the tested
footprint approaches down to angle 1e-7. The separator identity and
polar collapse hold to roundoff. A moderate geometry refinement from
20 angular degrees/40 longitudes to 24/56 reduces independent-probe
field-alignment errors from 9.75e-6 to 7.09e-7 (closed) and 7.61e-7 to
1.49e-7 (cap). These are probe results, not uniform error bounds.

**The corrected geometry has not yet been used for the dynamic
histories above.** Both boundary-source tables and work forms have now
been rebuilt for the steady control below. Full volume energy still
needs a consistent rebuild before a new dynamic solve. Mixing old
source tables with a new Jacobian would create another inconsistency.

Steady closure isolates the remaining question
----------------------------------------------

At steady state the equation is :math:`D x=-f`; neither :math:`H` nor
volume magnetic integration enters. The independent conditions are then
:math:`\operatorname{curl}_S E=0` and equality of the two endpoint
electric covectors. They can be tested without estimating a temporal
derivative or rebuilding magnetic energy. This is a necessary test of
the model, not a replacement for dynamic and energy validation.

``steady_geometry.py`` rebuilds both loads from one explicitly supplied
geometry and rejects source tables with a different geometry hash.
It eliminates tied lifting coordinates by substitution, retaining
their entire physical field and every boundary-work cross term.
The preceding potential coordinate changes are reused, but no old
source integral is substituted for a new geometric calculation.

The old-geometry control reproduces the preceding steady solution to
6.18e-12 in boundary-work norm. Its independently evaluated endpoint
defects are 0.64454% (closed) and 0.25336% (cap), stable between source
quadrature orders 16 and 24. Thus this part of the discrepancy cannot
be explained by time stepping, startup, or volume-energy quadrature.
The steady curl diagnostic uses :math:`|E|/r` as its scale; it must not
be compared directly with the dynamic, normal-rate-normalized errors
above.

``steady-geometry-regular.json`` completes the corrected-geometry
re-solve. Closed endpoint error changes from 0.64454% to 0.64319%;
cap error changes from 0.25336% to 0.25347%. The new source-order
16/24 checks agree. The geometry correction is necessary, but these
controlled results rule it out as the principal explanation for the
measured steady mismatch. Rebuilding a larger volume-energy matrix
cannot fix that steady mismatch either.

``closed_current_space.py`` provides a separate nested comparison:
only the closed FAC radial degree increases. Each added mode carries
equal and opposite endpoint currents, so it needs no net-current
constraint, cap lifting, or additional upper boundary condition.
Both Hall cross-work directions are retained. This control has no
dynamic or energy acceptance claim.

The completed ``steady-closed-p3-p5.json`` comparison checks three
closed and two cap field lines. Increasing closed FAC degree 3 to 4
and 5 barely changes their errors: the largest closed endpoint error
is 1.1202%, 1.1211%, 1.1216%; the largest cap error stays 0.90285%.
Thus these missing closed radial modes are not the main limitation.
They are not promoted as a remedy merely because they enlarge the
system.

Separate the potential and FAC angular limitations
--------------------------------------------------

Doubling only the lower potential's radial intervals from four to eight
does not cure endpoint mapping either: the matched closed error is
0.64179%, versus 0.64319%. Some local electric curls improve, but not
uniformly. Adding another 400 coordinates in that direction is not an
effective remedy for the measured mapping error.

``steady_longitude.py`` instead examines off-grid rings in the
**geographic apex-chart longitude**, not magnetic longitude or
geographic spherical-harmonic order. Fourth-order spatial differences
at steps 2e-4 and 1e-4 agree. With the eight-interval, order-12 trial,
95.3% and 99.6% of closed near-footprint curl power lies above order 12,
mainly at orders 13--16. These are unweighted ring powers using the
source interpolant, not global area norms or source-error bounds.

Increasing only the lower potential longitude order from 12 to 16,
using the original four radial intervals, adds 240 coordinates.
Independent direct-source probes show closed curl errors decrease
from 0.35267%/0.21619% to 0.01578%/0.04177% on the two matched legs,
scaled by :math:`|E|/r`. However, closed endpoint mapping remains
0.65190%, and cap mapping remains 0.25336%. Thus improving the lower
Faraday equation is not sufficient to fix the mapping equation.

The endpoint diagnostic identifies a different restricted space:
99.48%, 99.65% and 99.77% of the closed mapping **covector** error
power on the three tested rings is above order 12, predominantly
orders 13--16. The FAC trial still ends at order 12. This is consistent
with the two weak tests: divergence-free sheet-current variations
test surface Faraday, while transported FAC variations test endpoint
potential equality. Enlarging only the former need not resolve the
latter. It motivates a controlled angular FAC re-solve, not a change
to Faraday's law or the electrical boundary conditions.

The distinction follows directly from integration by parts. For a
smooth lower test potential :math:`\chi`,

.. math::

   \int_{S_I}(n\times\nabla_S\chi)\cdot E_I\,dA
      =-\int_{S_I}\chi\,\operatorname{curl}_S E_I\,dA.

Once :math:`E_I=-\nabla_S\Phi_I`, a closed-current variation with
opposite endpoint flux densities :math:`+\delta I,-\delta I` gives

.. math::

   \int_{S_I}\delta K\cdot E_I\,dA
      =\int\delta I(\Phi_1-\Phi_0)\,d\gamma\,dv.

The finite system tests only the retained :math:`\chi` and
:math:`\delta I`. A converged linear solve cannot enforce the omitted
angular moments. This explains why refining potential modes alone can
improve electric curls without improving field-line mapping, and why
adding radial FAC modes can miss an angular defect. Interface terms
still require their explicit transmission conditions; these smooth
identities do not replace the separating-sheet checks.

The controlled re-solve ``steady-closed-m12-m16.json`` supports this
diagnosis. With the order-16 potential fixed, closed FAC longitude
orders 12, 14 and 16 give maximum direct endpoint errors over the
three closed probes of **1.1328%, 0.4467%, 0.3035%**. Only 32 current
coordinates are added at order 16; radial degree, geometry, conductance,
upper impedance and imposed drive are unchanged. Individual point
errors are not all monotone. The closed ring mapping RMS changes from
0.8969%/1.8161%/2.1299% to 0.2221%/0.4645%/0.8596%, with 94.5--96.6%
of the remaining covector-error power now above order 16.

This is a targeted improvement, not complete closure: a near-footprint
direct curl increases from 0.2884% to 1.1919%, and cap endpoint error
still reaches 0.8795%. More current freedom needs sufficient potential
freedom too. The remaining cap, sheet and upper angular spaces have
not been refined in this control. No new dynamic history or energy
claim follows from these steady results.

``steady-lower20-closed-m12-m16.json`` completes a balanced follow-up:
only the lower potential order rises to 20, retaining four radial
intervals. With that potential fixed, FAC orders 12/14/16 give maximum
direct closed mapping errors **1.1364%/0.4447%/0.3015%**. At FAC order
16, increasing potential order 16 to 20 reduces the largest direct
closed curl among the six matched endpoints from **1.1919% to 0.1380%**.
Thus both types of equation improve when their two trial spaces are
refined together. This does not imply uniform pointwise convergence.
The final closed ring mapping RMS is 0.2225%/0.4691%/0.8594%; the
near-footprint curl RMS falls from 1.2943%/1.1292% to 0.4696%/0.3194%.
These finite probes and rings still do not establish full acceptance.

The cap extension of the same ring diagnostic is an important negative
control. Its mapping errors remain 0.40--1.01% in ring RMS, but
91.8--99.5% of their covector-error power is **within** orders 0--12,
mostly orders 0--2. Therefore the closed-line angular remedy must not
be assumed to fix cap mapping. This motivates the separate radial-profile
control below. The source-interpolated ring diagnostic localizes that
question; by itself it does not establish the cause.

Exact reports and reproduction commands live in
``docs/validation/igrf_interface_potential_audit_2026-10-14/README.rst``.

Bounded cap-current control
------------------------------

``cap_current_space.py`` isolates the radial part of the remaining cap
error without changing its singularity or electrical boundary laws.
With :math:`t=\sin\gamma`, additional profiles start from

.. math::

   h_{pm}(\gamma,v)=
   \frac{P_p(2t-1)-(-1)^p}{t}
   (\cos\gamma)^m F_m(v),\qquad p\geq4,

where :math:`F_m` is the real Fourier sine or cosine (one for zero
order). The numerator vanishes at grazing, so these are bounded
additions to :math:`\alpha`; they introduce no new transmission residue.
Their polar factor is the same as the original cap currents.

Each column is made net-current-free by subtracting a multiple of
the existing constant profile :math:`h_0=(P_1+P_0)/t=2`:

.. math::

   \widetilde h_{pm}=h_{pm}
      -h_0\frac{\int |F|h_{pm}\,du\,dv}
                    {\int |F|h_0\,du\,dv}.

The subtraction uses conserved tube flux, not an unweighted spatial
mean. Together with the original globally balanced current space this
spans the full enlarged balanced space. It does **not** impose an
additional physical zero-current condition on each cap. A rank test
checks that statement, and independent dipole derivatives check
:math:`\operatorname{div}_S K=-\alpha B_r` at both endpoints and on
both legs. The upper magnetic trace is :math:`-n\times K`; the upper
load is :math:`g=-K`. No new radial conducting path is introduced.

The control adds degrees four and five only at longitude orders zero
through two: ten then twenty additional coordinates in total. It
retains both nonsymmetric Hall cross-work directions and the upper
drive work. The steady solve requires no magnetic energy matrix; its
success would not validate a dynamic history.

The completed control ``steady-cap-p3-p5.json`` retains the preceding
lower potential order 20 and closed FAC order 16. At the same direct
source-order-24 probes, the maximum cap endpoint errors for degrees
three, four and five are **0.9309%, 0.2074%, 0.1823%**, adding zero,
ten and twenty coordinates respectively. The global net-current
coordinate defect is 4.10e-18 relative to its row and coordinate norms.
Both boundaries retain a positive symmetric work form. Neither result
is a new magnetic-energy convergence test.

``steady-cap-p5-spectrum.json`` checks the same final state over 128
off-grid longitudes per ring. At cap angles 0.15 and 0.4, with both legs
retained, mapping RMS changes from
**0.9279%/1.0145%/0.5734%/0.3950%** to
**0.3506%/0.1795%/0.1666%/0.04534%**. Thus the improvement is not just
at a few favourable longitudes. Ring powers are still unweighted in
chart longitude, not global surface-area norms.

The remaining error has more than one component. On the near-grazing
ring, 41.6% and 77.2% of mapping-covector power is now above cap angular
order 12; farther away, order three is prominent, whereas only orders
zero through two received extra radial freedom. Closed mapping remains
essentially unchanged. Individual cap point errors are not monotone:
the angle-0.4 leg-zero error rises from 0.1249% to 0.1823% between the
last two levels. The maximum direct closed curl rises from 0.1380% to
0.2103%, and its near-footprint ring RMS from 0.4696% to 0.6262%.

``steady-cap-p5-direct32.json`` checks the identical state hash with
finer direct Green quadrature, not a re-solve. Order 24 to 32 changes
the cap mapping error ratios by at most 2.49e-10. The largest change
in the closed curl ratio is 2.79e-5; these derivative errors are not
claimed quadrature-exact. Independently differentiated boundary loads
obey :math:`\operatorname{div}_S K=-\alpha B_r` below and
:math:`\operatorname{div}_S g=\alpha B_r` above, with maximum defect
1.28e-6 scaled by load magnitude over radius. The FAC side is evaluated
from the solved transported amplitudes and the background field, not
from that differentiated boundary load. This checks off-interface
boundary current continuity on this steady state, not volume Ampere,
separating-sheet transmission, or a dynamic energy budget.

Consequently bounded cap-current enrichment is a useful representation,
not a standalone finished fix. The next spatial control must coordinate
potential resolution with the current modes identified by these
residuals. It must retain the unchanged load laws and independent checks;
there is no evidence here for choosing a smoothing width, filtering FAC,
or treating the algebraic solve as full physical acceptance.

Shared shapes and coordinated refinement
-----------------------------------------

The next controlled comparison retains the analytic potential space
and raises closed FAC longitude order from 16 to 20. With lower
potential order 20 fixed, the three direct closed mapping errors change
from 0.1074%/0.2076%/0.3015% to **0.02906%/0.03545%/0.23936%**.
Increasing potential order to 24 gives
**0.03004%/0.03566%/0.23378%** at the same current order. However,
the largest local closed curl is not monotone: it changes from
0.1660% to 0.2042% in this last potential comparison. These are steady
controls, not a demonstration of uniform convergence or dynamics.
The reports are ``steady-lower20-closed-m12-m20.json`` and
``steady-lower24-closed-m12-m20.json``.

The combined ``steady-lower24-closed20-cap-p5-m3.json`` control then
adds bounded cap radial degrees four and five through longitude order
three. At the final level the two closed probes give
0.03579%/0.23320%, and the four cap probes give
**0.08194%/0.13719%/0.04680%/0.04170%**. Its 128-longitude ring
check, ``coordinated24-spectrum.json``, gives closed mapping RMS
**0.1130%/0.1502%/0.6602%**, versus 0.2226%/0.4691%/0.8596% before
this coordinated refinement. Cap ring RMS is
**0.2863%/0.1698%/0.09780%/0.03460%**. Near-footprint closed curl
RMS is 0.4726%/0.3176%. The largest sampled direct closed curl is
0.2647%, illustrating why neither a few mapping probes nor an
algebraic residual should be used alone for acceptance.

Re-evaluating that final steady state with direct source order 32
(``coordinated24-direct32.json``) changes the mapping ratios by at most
3.45e-7, or 0.0000345 percentage points. The largest sampled current
continuity defect falls from 5.45e-5 to **1.32e-6** relative to
:math:`|K|/a`; the largest closed curl becomes 0.2663%. This distinguishes
source quadrature error in the differentiated currents from the
remaining closure/representation error. It does not establish volume
Ampere or interface transmission on a dynamic trajectory.

Sharing numerical shapes must not identify independent physical
amplitudes. A scalar Green function can supply both
:math:`\nabla_S\chi` for CF current and
:math:`n\times\nabla_S\chi` for a DF potential load. But the new
``steady-cap-p5-paired.json`` control **rejects** simply appending
twenty such rotated current arrays to the existing lower potential
space. The functions nearly duplicate existing potentials; resolving
their small remainders amplifies source interpolation and integration
errors. Closed mapping at the angle-0.8 probe deteriorates from
0.2079% to 4.9450%, and the off-grid ring checks also deteriorate.
No trajectory is evolved from this trial.

In particular, separately interpolated Cartesian components of a
gradient are not automatically the gradient of one scalar interpolant.
At the angle-1.3 closed probes, the raw cap-current interpolation error
is only about 1.3--1.6e-5 relative, but the solved paired amplitudes
amplify its contribution to the potential load. An invertible basis
change and a positive work matrix cannot repair that representation
error. There is no justification here for dropping small singular
values or adding a smoothing width.

The retained simplification is an exact shared Legendre/Fourier layout
for all current profiles, including independent cap legs and the
separating sheets. ``refined_current_coordinates`` embeds the different
retained spaces without a projection or loss of modes. Potential and
current magnetic fields also use the same harmonic evaluation basis in
the energy calculation. This reuses numerical machinery without
equating their distinct physical degrees of freedom.

Boundary-trace energy assembly
-------------------------------

``trace_energy.py`` rebuilds the full energy for the corrected geometry
and refined current coordinates. It does not reuse old-geometry energy.
For :math:`b=\nabla\psi`, define the lower scalar jump
:math:`\chi=\psi_{\rm gap}(a)-\psi_{\rm ball}(a)` and upper trace
:math:`U=\psi(R)`. For each harmonic degree :math:`\ell\geq1`,

.. math::

   \psi_\ell(r)=
   (r/R)^\ell\left[U_\ell-
      \frac{\ell}{2\ell+1}(a/R)^{\ell+1}\chi_\ell\right]
   +\frac{\ell}{2\ell+1}(a/r)^{\ell+1}\chi_\ell.

This enforces normal continuity with the regular lower ball. For any
solenoidal particular current field :math:`b_J`, Green's identity gives

.. math::

   \langle\nabla\psi,b_J\rangle_{\rm gap+ball}
       =-\int_{r=a}\chi b_{Jr}\,dA
        +\int_{r=R}U b_{Jr}\,dA.

Thus only current--current energy needs volume integration. All
potential--potential and potential--current terms follow from the two
traces, including their lower-ball contribution. The total-upper-trace
coordinate still requires subtracting the particular current field's
upper scalar trace; that correction is included before forming energy.
It is not a zero-normal-field condition.

An independent manufactured solenoidal field with nonzero curl and
toroidal energy verifies the entire matrix against direct volume and
lower-ball quadrature. This is an implementation identity, not full
IGRF validation. The energy rank check still rejects unresolved modes
without shifting eigenvalues or filtering coordinates. A new history
requires its own boundary, current, ribbon and energy uncertainty checks.

The initial ``coordinated24-energy64`` solve has 3,123 independent
coordinates. Its smallest diagonally scaled energy eigenvalue is
1.65e-5, versus a 6.19e-12 numerical-rank threshold; no coordinates are
discarded. It evolves from the separately verified steady state with
the unchanged smooth twenty-second drive, sampled at 0, 1, 5, 20 and
60 seconds. The initial coefficient difference is 6.27e-12 relative.
The history SHA256 is
``c762b664dd4568464ea9c44bc8aab03badc79ce6718264883f7836eb4c1215fa``.
This history is superseded by the corrected-projection re-solve below;
its checks document the isolation of the error, not current acceptance.

``coordinated24-energy-checks.json`` integrates the sum of potential
and current fields before squaring, including the lower ball. At
harmonic cutoff 64 and radial order 64 it agrees with the boundary-trace
energy to 3.9e-15 relative. Changing radial order 32 to 64 changes energy
by less than 1.3e-13. These are strong checks of the complete energy
assembly, not a physical truncation-error bound. On that fixed history,
the cutoff-48 to cutoff-64 energy increment is up to **0.234%** of
the cutoff-64 energy; cutoff 32 omits up to 0.674%. Source radial
interpolation and the remaining harmonic tail are separate errors.
The algebraic work balance alone is not counted as independent physical
acceptance.

``coordinated24-current-checks.json`` uses this same history, including
its nonzero ODE rates. At 45% and 97% of the gap's radial extent, fresh
volume/sheet current integrals are compared with the stored radial
interpolant and with the CF current implied by
:math:`(r^2j_r)'/[r\ell(\ell+1)]`. Through harmonic degree 48, relative
interpolation errors are at most 3.32e-7 and 2.24e-6 respectively;
CF Ampere defects are at most 2.43e-8 and 4.12e-7. Through degree 64,
the largest interpolation defect is 5.80e-6 and the largest CF defect
is 6.21e-5. Source order 80 to 96 changes these moments by at most
5.09e-8 relative. The comparison includes both separating half sheets,
and does not differentiate a time-interpolated solution to obtain the
rates. These are finite harmonic moment checks, not pointwise current
norms of a delta sheet or a complete interface/Faraday verification.

Geometry evaluation now contracts each exact (angle, along-line
fraction) pair once before its Fourier evaluation. Shell rules repeat
these pairs at many longitudes; neither their values nor their
derivatives are interpolated again. A 512-point fixed-IGRF comparison
took 0.0052 s for the complete Jacobian versus 0.410 s for the previous
position-only contraction, with positions agreeing within 2.4e-14.
This is a local timing, not a claimed end-to-end speedup. Harmonic
source integration is also batched to bound temporary memory without
omitting any nodes or modes. The changed geometry/current/energy tests
pass; completed numerical source preparations still need their own
resolution checks.

Corrected upper-potential projection
-------------------------------------

The upper free-potential gradient was projected with order 32 on the
endpoint-transformed quadrature. This resolves its low-order input
shapes but not their products with all degree-64 harmonic test functions.
The same error is reproduced independently with a known degree-16
Legendre potential: its projection through degree 64 has spurious
coefficients as large as 0.276 at order 32, versus less than 1e-12 at
order 64. The lower rule already splits four radial intervals and does
not have this quadrature error.

``coordinated24-projection-checks.json`` holds the old history, current
sources and boundary electric fields fixed. Correcting only its upper
potential projection reduces the worst sampled upper normal Faraday
residual from 37.07% to 2.11%. Not every probe improves, and lower
normal rates change by less than 2.4e-10 relative. Thus this identifies
one real integration bug, not the cause of every residual.

``coordinated24-energy64-projection64.npz`` subsequently rebuilds the
energy and re-solves with upper projection order 64. Its history SHA256
is ``a90b79cefaf989bb1a1e8afd195fa6155b5e0231bd8b7bae5403e7ce3a6f5443``.
The 3,123 coordinates, physical loads, FAC sources and lower free
potential traces are unchanged. Its smallest scaled energy eigenvalue
is 1.64e-5, well above the 6.19e-12 numerical threshold; no modes are
discarded. A separate cutoff-48 re-solve retains the same coordinates.
The saved states differ by at most 0.0407% in the degree-64 energy norm;
nonzero rates differ by at most 1.24%, largest at the first sample.
These comparisons do not establish local boundary convergence.

On the corrected degree-64 trajectory,
``coordinated24-corrected64-energy-checks.json`` independently integrates
the full current-plus-potential field and lower ball. It reproduces the
assembled energy to 5.2e-15 relative; doubling radial order from 32 to
64 changes energy by less than 1.3e-13. The degree-48 to degree-64
energy increment is up to 0.226%, not a remaining-tail bound.
``coordinated24-corrected64-current-checks.json`` evaluates fresh source
moments at 45% and 97% of the gap. Through harmonic degree 64, maximum
radial interpolation and CF Ampere defects are respectively 5.77e-6
and 6.21e-5 relative. Source order 80 to 96 changes moments by at most
5.09e-8. Both states and nonzero rates include both separating sheets.
These finite harmonic current checks do not certify pointwise sheet
traces or full volume Faraday.

Remaining boundary and ribbon discrepancy
------------------------------------------

``coordinated24-corrected48-checks.json`` and
``coordinated24-corrected64-checks.json`` evaluate each re-solved history
with its own magnetic cutoff and saved ODE rates. The following maxima
are over the fixed off-grid probes, not global error bounds:

.. list-table:: Same-trajectory dynamic checks
   :header-rows: 1

   * - Magnetic cutoff
     - Upper normal Faraday
     - Lower normal Faraday
     - Closed ribbon
     - Cap ribbon
   * - 48
     - 1.11%
     - 8.81%
     - 6.59%
     - 1.02%
   * - 64
     - 1.34%
     - 9.79%
     - 10.71%
     - 0.852%

Normal Faraday uses the post-initial time norm relative to the normal
magnetic rate. Ribbon errors use each endpoint electric-field scale and
the maximum over saved times. These are different normalizations.
Increasing ribbon order 48 to 72 changes the worst closed-line result
by less than 1e-10 in the relative ratio. Reintegrating boundary work at
order 48 gives a normalized energy balance defect below 7.1e-15 on the
degree-64 history. Thus neither ribbon integration nor boundary work
quadrature explains the remaining mismatch, and magnetic-cutoff
refinement is not uniformly convergent.

``coordinated24-corrected64-weak-refined.json`` tests surface Faraday by
integration by parts, independent of local finite differences and of
the evolution-matrix rows. This retains possible distributional curl
at interfaces. In the lower sphere's degree-1--64 harmonic norm the
dynamic defect is **1.753%** of the full normal-rate norm; 92.5% of its
squared norm lies in degrees 49--64. Native degrees 1--24 pass to
1.20e-8 relative. On the upper sphere the full defect is **0.591%**;
native degrees 1--16 pass to 3.98e-10. Surface order 64 to 80 changes
the lower/upper curl moments by 2.46e-12/2.42e-6 relative to their full
dynamic rate norms. Order 48 is insufficient for the upper high-degree
diagnostic, even though it suffices for boundary work. Passing a work
integral does not certify all higher-frequency test functions.

``coordinated24-corrected64-normal-checks.json`` then replaces only the
lower free-potential normal rate by direct Biot--Savart integration of
its identical analytic divergence-free sheet current. Its spline knots
and observation singularity are integrated explicitly; there is no
displaced observation, smoothing width, or higher magnetic cutoff in
this contribution. The ODE state/rate, current-associated magnetic field,
regular upper correction and electric curl remain unchanged. Source
orders 12 to 20 change the total rate by at most 1.34e-5 relative.
Manufactured degree-1--3 normal fields agree within 1.96e-9 absolute,
and the integrated sphere area within 4.75e-12 relative.

This replacement **does not fix Faraday**: the sampled defects become
5.99--18.09%. It demonstrates that the lower magnetic continuation is
not locally converged, but also that merely evaluating that contribution
more accurately does not validate the already evolved solution. It is
not a new trajectory and must not inherit its energy certificate. A
consistent potential/current evolution and reconstruction must be
checked together. Remaining trial-space error and omitted current-field
harmonics have not been excluded by this control.

The current conclusions are therefore bounded: the upper projection bug
is fixed and independently reproduced; source-current, quadrature and
finite energy checks are strong; strong boundary and ribbon convergence
is still absent. No damping, singular-value truncation, fitted correction
or new physical boundary condition was introduced. The focused final
suite passes 140 tests in ``coordinated-final-tests.xml``; it does not
turn these failed physical acceptance checks into successes.

The remaining task is **compatible spatial reconstruction**, not merely
making the algebraic residual smaller. We still need convergence of the
independent lower/upper equations and endpoint mapping, followed by
volume ideality/Faraday and separating-surface checks on that same
trajectory, with an energy uncertainty assessment. Refining a trial
space beyond what its energy representation can distinguish is not a
valid convergence experiment. Finite-area or off-interface observables
must be specified where the selected model permits singular traces.

Current evidence does not establish a fundamental contradiction, but it
also does not justify promising that resolution alone will solve the
remaining problem. No physical boundary condition is changed to hide a
failed check.

Earlier development record
---------------------------


The broadest new round found and corrected leakage of a scalar-potential
gauge into magnetic harmonics. Gradient-based projection and a same-rule
harmonic Gram matrix remove a large quadrature artifact without changing
FAC or the physical boundary laws. The time solver now rejects energy
matrices whose small positive eigenvalues are only numerical roundoff;
it does not regularize them or silently discard modes. A faster evaluation
of the same boundary geometry makes these checks cheaper.

**The corrected coupled trajectory still fails full validation.** Its
independently evaluated lower Faraday errors are approximately 9.07%,
4.17% and 8.41%, and its unretained SH17--48 moments have a 2.29% defect.
Endpoint/ribbon mismatches persist even in the initial steady state
(0.67% closed, 0.25% cap), reaching about 1.71% dynamically. Current
checks remain accurate and the finite energy budget closes, but neither
fact certifies the failed boundary or complete ideal electric
reconstruction. The fuller evidence, numerical-rank failure, quadrature
qualifications and reproduction command are at the front of
``docs/validation/igrf_interface_potential_audit_2026-10-14/README.rst``.

The following paragraphs are the preceding development record. They
must not be read as acceptance of the new trajectory.

Earlier controls separated three numerical issues: a history-selection
bug in the source-comparison diagnostic (now fixed), loss of the
gradient identity when potential-gradient components are interpolated
independently, and unnecessary polar structure in the prescribed cap
potential lifting. The new lifting preserves the physical grazing
residue and FAC, removes that unnecessary polar density, and reuses
every original current/potential energy pairing. A conditional polar
steady-curl test improves by about 33 times, but not every region improves.

Three coupled re-solves have their own boundary and current checks.
The order-3 history also has interface and independently re-integrated
energy controls. An independent Biot--Savart calculation now evaluates
the lower regional potential's normal field without harmonic truncation.
At regional orders 2, 3, 5, the lower Faraday errors at the cap and two
closed probes are respectively (7.14%, 3.00%, 8.05%),
(6.39%, 2.64%, 9.01%), and (9.64%, 1.80%, 4.52%).
The order-3 direct quadrature converges to much better than the size of
those errors. **The diagnostic reconstruction is no longer an adequate
explanation for the remaining boundary failure.** The defect also
persists in the evolving part, not only at the initial steady state.

Finite-area current checks remain below 3.09e-6 for state and 2.64e-5
for rate; the finite-dimensional energy budgets close. The independent
order-3 energy-cutoff increments remain about 0.44% and 0.45%, not tail
bounds. These successes do not certify the failed boundary equation or
the full ideal electric reconstruction. The current equations, reports,
limitations and reproduction command are at the front of
``docs/validation/igrf_interface_potential_audit_2026-10-14/README.rst``.

The paragraphs below describe the preceding constraint and representation
experiments; they do not override the incomplete status above.

The constraint audit finds no overdetermination of the finite
IGRF system: all 1875 evolved coordinates are independent, the complete
energy is positive, and neither boundary normal magnetic field is
independently clamped. Only 100 singular-residue conditions constrain
the 250 lifting coordinates; fixing their remaining bounded part is a
trial-space choice. Independent lower potentials must represent that
freedom adequately. This distinction does not establish the continuum
electric reconstruction theorem.

The lower scalar equation is genuinely degenerate where the background
field is tangent to the ionosphere. A manufactured Hall/dipole solution
now tests smooth passage through that equator without any singularity
shift. Actual IGRF curvature samples have nonzero transverse crossing.
Local B-spline potential trials, source-interpolation controls, and
separately refined radial/longitude integration test the unresolved
steady equation with FAC held fixed. These are **conditional boundary
tests, not new validated coupled trajectories**; see the current audit
at the front of ``docs/validation/igrf_interface_potential_audit_2026-10-14/README.rst``.
Balanced local refinement reduces the two closed-probe steady curls
from 7.58e-10/5.78e-10 to 4.37e-10/7.90e-11 B*/second. The cap reaches
the measured source-interpolation floor. These improvements do not
establish uniform convergence or validate a new dynamic trajectory.

The lower-equation audit separates an incorrectly assembled
equation from unresolved moments. Independent integration of the actual
constitutive electric field agrees with the retained SH1--16 Faraday
equations within 6.70e-8 of the normal-rate scale on a finer rule.
The SH17--48 defect remains 4.946%, confirmed by two diagnostic rules.
The weak-form identity implies the exact lower Faraday equation for
arbitrary potential variations; a finite trial space enforces only its
moments. This supports a representation limitation, not full gap
electric reconstruction or uniform convergence.

New shared footprint value/slope functions, combined with the known
logarithmic curvature term, reduce that unresolved-band defect to
3.984% and 3.426% at regional orders 3 and 5. Their lower point errors
are respectively 4.10%, 4.91%, 9.55% and 10.07%, 2.74%, 4.41%.
**This is not the completed fix.** Currents, interfaces and energy were
checked on those exact histories. The order-5 energy cutoff 32 is
necessarily rank deficient: it has fewer scalar harmonics than lower
potential coordinates. The audit diagnoses that mismatch explicitly
and checks energy on a fixed history without requiring another ODE
solve. No eigenvalue shift, filtering or residual subtraction was used.

A controlled 64x160 work re-solve in the same completed order-3 space
changes the state/rate energy norms by only 3.34e-8/1.72e-7 and leaves
the lower defects at 4.101%, 4.907%, 9.549%. This rules out amplified
work-integration error as the dominant mechanism in that trial. The
remaining unresolved boundary structure has not been removed or accepted.

The current equations and evidence are at the front of
``docs/validation/igrf_interface_potential_audit_2026-10-14/README.rst``.
The following paragraphs describe preceding trials; they do not override
the incomplete status above.

The latest lower-closure investigation rules out work-quadrature refinement
alone as the cure. It identifies near-redundancy between added footprint
potentials and the older bounded cap-potential corrections. Replacing those
corrections by a shared-equator, interface-aligned scalar-jump space restores
well-conditioned positive energy without deleting FAC or sheet modes.
The lower errors improve to approximately 3.03%, 4.00%, 10.14%, using 1675
evolved coordinates rather than the preceding SH24 trial's 1711. However,
the two tested regional orders do not give uniform convergence; the model
is **not accepted** on that evidence. Currents and energy have been checked
on those exact new histories, not borrowed from an earlier solve.

``lower-closure-summary.json`` in the interface-potential audit joins the
new evidence. Its magnetic-rate control shows that the worst lower error
cannot mainly be attributed to magnetic harmonic truncation: the latter
changes that probe by 0.44%, versus a 10.14% Faraday defect. A separate
logarithmic-trace experiment tests the x^2 log|x| potential response implied
by a changing sheet's logarithmic magnetic field. Its independent coupled
checks give lower defects 4.29%, 2.63%, 10.13%: the local asymptotic argument
does **not** cure the worst discrepancy. Its current and energy checks
remain successful on that same trajectory (``lower-logarithmic-summary``),
but do not certify the failed boundary equation. An independent source-
interpolation control changes curl E by only 0.00434% of the normal-rate
scale at the worst probe, ruling out that particular explanation there.
Two further re-solves also fail uniform improvement: increasing regional
order to 5 gives 8.91%, 2.48%, 7.71%, while increasing smooth lower degree
to SH24 at regional order 3 gives 9.55%, 3.21%, 8.74%. The order-5 coarse
energy matrix is nearly singular; that time solve was stopped, not
regularized. These two trajectories have their own current, interface
and algebraic-energy checks, but not established energy-cutoff uncertainty.
The remaining coupled boundary error is not fully explained or fixed.
Details and the earlier comparison follow below.

The latest boundary-closure audit replaces cancellation of an arbitrary
particular magnetic trace by a direct surface-current decomposition.
The total upper scalar potential is the independent trace; conserved
endpoint currents supply its complementary curl-free load. Its full
transmission cusp and the regular magnetic correction participate in
all energy cross terms, including the lower ball. There is no new
boundary law, exterior state, radial conducting field line, smoothing,
singularity shift or deleted solver mode.

This improves the upper near-grazing Faraday error substantially:
the previous 40.5% defect becomes 4.24%, 2.39%, 2.64% across lower
potential degrees 12, 16, 24 with the same new order-10 upper space.
These are separately re-solved histories, not postprocessed residuals.
The lower work now uses one complete source-aligned 24x64 quadrature
for every term. The new lower modes have zero upper scalar trace and
their complete magnetic energy is checked independently.

**The lower closure remains unresolved.** Its cap and two closed-region
Faraday errors are respectively 4.07%, 13.30%, 16.15% at degree 12;
5.99%, 10.82%, 8.88% at degree 16; and 6.33%, 4.91%, 14.20% at degree
24. This is not uniform convergence. The smaller spaces are exact
subspaces of the larger ones, and the state/rate changes in energy
norm decrease, but that does not certify their spatial derivatives.
An additional conditional closed-current potential enrichment is also
inconclusive and has not been added to the coupled model.

Two tempting lower-work shortcuts were rejected. Squaring truncated
harmonic source traces loses source--source work; mixing that calculation
with only a direct source block can destroy discrete passivity. The
solver now checks passivity before evolution and refuses a failed form
instead of shifting eigenvalues or suppressing modes.

Boundary, current and energy checks use the same trajectory hashes.
Four finite-area Ampere tests stay below 3.09e-6 for the state and
2.64e-5 for its ODE rate. The upper grazing and both lower-footprint
electric differences decrease toward their interfaces on the degree-24
history. Energy and work are positive, and discrete budgets close at
floating-point accuracy. Changing energy cutoff 48 to 32 on each
identical trajectory changes energy by about 0.4436% and its rate by
0.4522%. These are measured increments, not tail bounds or substitutes
for the failed lower/electric reconstruction checks.

The current results and reproducible equations are in
``docs/validation/igrf_interface_potential_audit_2026-10-14/README.rst``;
``closure-summary.json`` joins their evidence. This remains a fixed-2020
IGRF benchmark, not MAGE validation. The experimental gap remains outside
the production ``Simulation`` API. The following sections describe earlier
experiments; they do not override the present incomplete status.

The earlier :ref:`consistent-work audit <igrf-consistent-work>` identifies
and fixes the underintegration that made lower-potential enrichment
deteriorate. With consistent work integration, matched current refinement
reduces the independent steady closed-region error from 6.24% to 3.49%
to 1.90%; increasing the lower potential degree now improves it too.
The same-trajectory dynamic, current and energy checks below remain
separate acceptance requirements. In particular, small endpoint errors
or a small algebraic energy residual do not establish surface Faraday.

The subsequent :ref:`upper-residual investigation <igrf-upper-residual>`
finds that the 45.93% upper Faraday defect is predominantly an existing
steady spatial residual. Source/stencil controls and conditional
potential-space comparisons identify unresolved boundary structure,
particularly near grazing. Interface-aware scalar traces are promising,
and the subsequent coupled test now includes their harmonic continuation
and every energy cross term. With regional degrees 6, 8, 10, the original
upper-probe Faraday error falls from 65.21% to 25.98% to 11.77%. However,
near-grazing errors plateau between degrees 8 and 10 and lower-boundary
errors remain. This is progress, not full convergence. The same new
trajectories pass finite-area current checks and have positive energy,
but no new trajectory is accepted. Details and reproducible drivers are
in ``docs/validation/igrf_interface_potential_audit_2026-10-14/README.rst``.

The finer upper-work preparation encountered an intermediate filament
quadrature failure. The repaired calculation retains the same kernel
and explicitly includes the longitude-integrated filament error in the
unchanged final-field tolerance. The failing group now passes a tighter
tolerance repeat and agrees with independent two-dimensional sheet
integration within 1.10e-12. The checkpointed preparation is now complete.
Four new re-solves (regional degrees
8 and 10, energy cutoffs 32 and 48) show that finer upper work does
**not** remove the plateau: near-grazing Faraday errors change from
163.864% to 164.114% and from 168.799% to 168.669%, respectively, at
energy cutoff 48. These are local errors normalized by the normal-rate
time norm; the nonzero steady electric curls also remain. The solution
changes by only about 2.7e-6 in magnetic-energy norm.

Boundary, current and energy reports reference the same new trajectory
hashes. Cutoff-48 current-contour errors stay below 3.084e-6 (state)
and 2.623e-5 (rate). Every new energy matrix is positive and its
algebraic budget closes, but independently changing the energy cutoff
from 32 to 48 still changes energy by 0.4456% and its rate by 0.4731%
on the identical history. These are measured increments, not bounds on
the remaining tail. The tested upper-work quadrature is therefore not
the dominant plateau mechanism. Coupled spatial/trace consistency,
full ribbon and broader interface convergence remain unresolved;
none is replaced by the successful algebraic energy check.

The earlier 29--30% cap and 67--78% closed endpoint failures belong to
the older low-current-order histories, not to these new solutions.
All ribbon comparisons use actual field-line geometry and the full
changing magnetic flux, not Cartesian components at differently
oriented endpoints. The remaining failures reject the tested finite
approximation; they do not prove that the continuum model has no
solution. The new Alfvén-loaded curved-gap mode remains outside the enabled
``Simulation`` API; this does not disable the existing Br-based model.
These results do not transfer acceptance to or from the dipole/MAGE pilot
in :doc:`gap_validation`.

The :ref:`endpoint-ribbon audit <igrf-endpoint-ribbon-history>` explains
why an independent full-electric check is necessary. It must pass
together with boundary Faraday, interface currents and independently
resolved energy on the same trajectory. Current-space refinement must
be tested separately from smooth magnetic-potential degree and quadrature.

The earlier :ref:`matched-current control <igrf-matched-current-space>`
identifies a major representation limitation: the FAC and separating
sheet spaces omitted important longitude orders. Enriching them together
reduces the **steady** closed-region error from 85.85% to 6.72% on an
independent, shifted probe grid, with no change in physical laws. That
is a substantial reduction, not full acceptance. The remaining error
and the then-unresolved lower-potential deterioration prevented a
joint-convergence claim. The new consistent-work study below resolves
that deterioration; it does not retroactively validate the old histories.

The :ref:`trace-space audit <igrf-trace-audit>` separates an
avoidable energy-quadrature inconsistency from a missing strong
footprint transmission condition. Both have mathematical repairs and
independent tests. Those earlier IGRF histories **fail off-grid
normal Faraday convergence**. Do not interpret those repairs as full-model
acceptance, or the earlier failed enrichments as accepted formulations.
The subsequent :ref:`grazing-current lifting <igrf-grazing-lifting>` also
resolves the continuous FAC cusp and demonstrates its local equation
against an independent analytic solution. Its global results remain
partial, not an accepted full model.

The :ref:`curve-integral control <igrf-curve-quadrature>` resolves a real
near-tangency magnetic quadrature failure without changing the current
profiles or enlarging the dynamical state. Its upper-boundary re-solves
converge closely with quadrature order, but leave the large normal-Faraday
residual essentially unchanged. Thus that integration failure is **not
the principal cause** of the remaining Faraday error in this history.

The :ref:`boundary-work and potential-space control <igrf-boundary-work>`
then isolates a restrictive cap-potential representation. Six independent
bounded cap modes improve the lower checks without changing FAC or the
interface law. Their potential-energy quadrature is refined explicitly.
The upper Faraday error remains large, and broader lower probes also
remain above acceptance: this is a better candidate, not full validation.

The subsequent :ref:`upper-transmission audit <igrf-upper-transmission>`
identifies a missing grazing-curve potential shape in non-axisymmetric
geometry. Its physically fixed amplitude removes the leading tested
tangential-E jump without adding states. Upper off-grid Faraday then
improves with potential degree, instead of deteriorating near grazing.
This is meaningful convergence evidence, **not full-model acceptance**:
lower-space convergence, full electric reconstruction and the independent
energy uncertainty budget are still incomplete.

Subsequent :ref:`source-space sheet inverses <igrf-sheet-green>` and
:ref:`continuous-sheet reconstruction <igrf-continuous-sheet>` show
convergence without an angular magnetic cutoff. The latter includes the
full poloidal and toroidal sheet field. A subsequent unprojected volume
inverse and full-energy checks are described in
:ref:`igrf-volume-green`. Independently loaded grazing-cap currents, total
IGRF energy and a new loaded solve were subsequently assembled in the
:ref:`source-space loaded experiment <igrf-source-loaded>` below. That
candidate also fails boundary-Faraday acceptance; the full-model status
above is unchanged.

The subsequent :ref:`endpoint-source study <igrf-endpoint-green>` resolves
the boundary-current integration for the declared grazing profiles and
tests harmonic freedom in the particular current inverse. It does not yet
supply a newly accepted loaded IGRF trajectory. The subsequent
:ref:`singular volume-current study <igrf-tube-green>` implements those
maps and a seven-state full-energy dipole control. Near-tangency volume
quadrature remains a separate acceptance requirement; neither component
result upgrades the general loaded-model status.

.. _igrf-consistent-work:

Consistent boundary work and joint trajectory checks
------------------------------------------------------------

The lower-degree deterioration was principally a quadrature error,
not a need to suppress potential modes. On the old angle-based
8-by-24 rule, degree-12 smooth-field work differs from a resolved rule
by approximately 60% at the lower boundary and 90% at the upper boundary
in the worst generalized eigenmodes. Increasing longitude samples alone
barely helps. Diagonal equilibration changes the solved probe electric
field by less than one part in a billion, ruling out roundoff as the
explanation in this experiment.

The repair changes the integration coordinate and resolves **all**
work blocks, including current--potential cross terms and forcing.
The ``dipole_mu`` quadrature coordinate is a change of variables only:
positions, tangents, surface measures and magnetic directions remain
those of the actual IGRF chart. Replacing only smooth--smooth work is
an unsuccessful diagnostic control, not an accepted discretization.
No singularity cutoff, residual penalty, eigenvalue shift, fitted
interface condition or SVD truncation is introduced.

At matched longitude order 8, fixing the full lower work reduces the
degree-12 independent closed error from 13.78% to 6.26%. Refining the
upper work as well gives 6.258%; its quadrature error therefore was
not the principal cause of this particular closed-region defect.
The subsequent 16-by-48 rule gives the following controlled re-solves:

.. list-table:: Independent closed probes, lower/upper potential degrees 12/12
   :header-rows: 1

   * - Matched current longitude order
     - Independent area error
     - Work-grid area error
   * - 8
     - 6.236%
     - 6.186%
   * - 10
     - 3.490%
     - 3.421%
   * - 12
     - 1.902%
     - 1.815%

These independent probes retain the shifted 10-by-32 rule and do not
enter the solve. At longitude order 12, lower potential degrees 8 and
12 give respectively **3.167% and 1.902%** on those same probes.
Thus potential enrichment now improves the solution instead of
deteriorating it. Cap work-grid errors are approximately 0.64%; these
are not independent cap-area certification.

Magnetic energy is integrated from spherical moments of the **same**
continuous volume and zero-thickness sheet currents, with radial Green
integrals, both transmission potentials, every cross term and the
regular lower ball. The harmonic degree is an energy-integration
parameter, not a replacement for the unprojected boundary or ribbon
fields. An independent manufactured current, ``alpha=1`` so ``j=B0``,
detects substantial near-upper aliasing in the first degree-48,
source-order-40 preparation. Source orders 80 and 120 reduce its
direct-shell error at ``r=1.4998`` to 1.28e-6 and 1.51e-7 respectively.
The first preparation is therefore a control, not certified energy.

The finite-area current diagnostic integrates volume and separating
sheet currents independently of magnetic circulation. Scalar-potential
circulation is exactly zero and is treated analytically, avoiding a
quadrature cancellation of large gradients. State and ODE-rate checks
use the identical saved history; no finite time differences are used.

**Completed same-trajectory result.** The final history in this study
uses matched current order 12, lower/upper potential degrees 12/16,
the 16-by-48 work rule, energy harmonic degree 48, source quadrature
80-by-128, 32 radial interpolation nodes and 64 energy-integration
nodes. It starts from steady state and uses the prescribed smooth
20-second drive. The following checks all use
``dynamic-fine-l48.npz``; none is borrowed from another trajectory.

.. list-table:: Independent checks on the final candidate
   :header-rows: 1

   * - Check
     - Result
   * - Cap endpoint ribbon, maximum over five times
     - 1.837% relative electric mismatch
   * - Closed endpoint ribbon, maximum over five times
     - 1.072% relative electric mismatch
   * - Finite-area Ampere, four loops, evolving state
     - At most 3.14e-6 relative time norm
   * - Finite-area Ampere, same loops, ODE rate
     - At most 2.63e-5 relative time norm
   * - Upper surface Faraday
     - 45.93% of the normal magnetic-rate time norm
   * - Lower surface Faraday, cap / two closed footpoints
     - 4.04% / 13.36% / 15.95% of their rate time norms

The surface-Faraday time norms exclude the exactly steady initial
rate. The full absolute values, including the nonzero initial curl
defect, are retained in the report. Scaling instead by ``|E|/r`` gives
2.07% above and 0.112%, 5.88%, 3.32% at the three lower probes.
Two spatial stencil widths agree closely; this is not a time-difference
error or evidence that the comparison should be discarded. It is a
failure of the tested physical approximation.

The energy study evaluates each refined metric on the **same** saved
state and rate before comparing results. Degree 24 to 48 changes energy
by up to 0.889%; degree 32 to 48 changes it by up to 0.446%, and the
energy-rate time norm by 0.457%. At fixed degree 32, the combined
source/radial/quadrature refinement changes energy by at most 8.9e-9
relative and the re-solved state by at most 7.4e-8 in its energy norm.
These are measured differences, not an upper bound on the remaining
harmonic tail. Independent harmonic-versus-unprojected field checks
still differ by about 3--30% on the sampled ribbons; pointwise field
accuracy must not be inferred from the smaller energy changes.

Upper degree 16 reduces the upper Faraday defect substantially relative
to degree 12, but further enrichment to 20 on this work rule is invalid
as a convergence claim: the worst smooth-work eigenmode error rises to
29%. Degree 16's corresponding work error is approximately 0.75%.
Thus the next spatial test must refine **all** affected work integrals
alongside the trial space. Replacing only smooth blocks, adding a penalty
or claiming success from the discrete energy identity is not justified.
The final candidate remains unaccepted and the production gate remains
unchanged.

See the :download:`same-trajectory energy comparison
<../validation/igrf_work_resolution_audit_2026-10-14/same-trajectory-energy.json>`,
:download:`boundary Faraday results
<../validation/igrf_work_resolution_audit_2026-10-14/boundaries-fine.json>`,
:download:`current results
<../validation/igrf_work_resolution_audit_2026-10-14/currents-fine.json>`,
:download:`cap ribbon results
<../validation/igrf_work_resolution_audit_2026-10-14/ribbon-cap-fine.json>` and
:download:`closed ribbon results
<../validation/igrf_work_resolution_audit_2026-10-14/ribbon-closed-fine.json>`.

The :download:`work-resolution results
<../validation/igrf_work_resolution_audit_2026-10-14/matched-offgrid.json>`
and :download:`lower-degree control
<../validation/igrf_work_resolution_audit_2026-10-14/lower-degree-m12.json>`
record the completed steady comparisons. The reproducible drivers and
same-trajectory reports are in
``docs/validation/igrf_work_resolution_audit_2026-10-14``.

.. _igrf-upper-residual:

Separating the steady upper residual from time evolution
---------------------------------------------------------

The later investigation retains exactly ``dynamic-fine-l48.npz``.
At its initial steady state the magnetic rate is effectively zero,
but the independently evaluated upper electric curl is 9.31793e-9
in B*/s. Separating the initial residual scaled by the drive amplitude
reduces the time-norm diagnostic from 45.93% to 3.00%, with the same
denominator. This decomposition locates the dominant error; it is NOT
permission to subtract that error from the model.

Refining the direct current-field evaluation from source order/curve
segments 16/128 to 32/256 changes that initial residual by only 0.0107%.
An analytic electric field independently verifies the curl sign and
chart metric. Increasing time accuracy or energy quadrature cannot
repair a steady residual that already fails Faraday.

Regular upper scalar-potential tests enforce the corresponding weak
curl equations. A fixed-state spectral diagnostic finds far larger
residual in omitted degrees 17--40 than in retained degrees 1--16.
Further direct probes confirm a larger error near the grazing curve.
Conditional upper re-solves with the sources held fixed show that
finer work quadrature alone barely changes the degree-16 residual.
Degree-20 enrichment still worsens one probe even on finer quadrature:
the earlier underintegration warning remains valid, but it was not a
complete explanation of the oscillatory spatial convergence.

Continuous, piecewise-polynomial scalar traces aligned with the actual
grazing curve improve the conditional near-grazing residual using fewer
coefficients than global SH. This is only a representation experiment.
Its work integrals interpolate frozen sources; independent Green probes
measure that interpolation error. Some smaller residuals approach this
uncertainty, intermediate orders are non-monotone, and the coupled
harmonic continuation, full energy and dynamics are not assembled.

See the :download:`upper-residual report
<../validation/igrf_upper_residual_audit_2026-10-14/report.json>` and
the accompanying ``README.rst`` and executable ``audit.py`` for the
controls and limitations. No boundary law, physical source, production
implementation or acceptance gate is changed by this investigation.

.. _igrf-matched-current-space:

Matched current and interface spaces
------------------------------------

The earlier degree-three solution's closed-line defect is dominated by
its omitted fourth longitude harmonic. Adding only closed volume FAC
modes through order 8 reduces the work-grid error from 85.90% to 46.66%.
Increasing their radial degree to 6 still leaves 34.91%; increasing the
lower potential degree to 12 instead leaves 44.34%. Neither is a fix.

The more effective refinement keeps the closed FAC, both cap FACs, both
separating sheets and their associated transmission potentials at the
same longitude order. Radial degree remains 3, and lower/upper potential
degrees remain 8/12. No new singularity profile, smoothing, truncation,
residual penalty or electrical boundary condition is introduced.
The existing Green maps are integrated once at the maximum order and
restricted exactly to the nested source functions.

.. list-table:: Coupled steady re-solves, relative endpoint area norms
   :header-rows: 1

   * - Longitude order
     - Independent closed probes
     - Closed work grid
     - Cap 0 work grid
     - Cap 1 work grid
   * - 3
     - 85.85%
     - 85.90%
     - 4.38%
     - 2.21%
   * - 4
     - 34.65%
     - 35.13%
     - 2.27%
     - 1.03%
   * - 6
     - 16.95%
     - 17.64%
     - 1.32%
     - 0.78%
   * - 8
     - 6.72%
     - 7.46%
     - 0.95%
     - 0.75%

The independent closed probes use 10 transverse Gauss nodes, 32
longitudes shifted by 0.137 radians, and both actual IGRF footpoints.
None are used in these solves. A separate 6-by-20 probe rule gives
6.45% at order 8; changing its source quadrature from 16 to 24 changes
that value from 6.4489% to 6.4484%. Thus the remaining error is not
explained by the tested probe-source quadrature. The cap numbers remain
work-grid diagnostics, not independently certified cap-area norms.

Negative controls remain important. At matched longitude order 8,
increasing the closed radial degree alone from 3 to 6 leaves a 7.66%
work-grid defect. Increasing the lower potential degree from 8 to 12
instead worsens it to 12.35%; refining only the closed lower work
quadrature to 10-by-32 still leaves 12.00%. These results rule out
claiming joint spatial convergence from the successful longitude
sequence. They do not establish that the continuum equations fail.

The :download:`matched-space report
<../validation/igrf_closed_audit_2026-10-14/complete-longitude-q8.json>`,
:download:`independent probe report
<../validation/igrf_closed_audit_2026-10-14/offgrid-q10.json>` and
:download:`reproduction notes
<../validation/igrf_closed_audit_2026-10-14/README.rst>` preserve the
re-solves and controls. Their states are steady only. They must not be
combined with an older energy matrix or trajectory to claim dynamic
validation. The Alfvén-loaded curved-gap production guard is unchanged.

.. _igrf-endpoint-ribbon-history:

Independent endpoint-ribbon audit
---------------------------------

The necessary equation on the fixed field-line chart is

.. math::

   E_1\cdot X_i(1)-E_0\cdot X_i(0)
       +\int_0^1\dot b\cdot(X_s\times X_i)\,ds=0,
       \qquad i=1,2.

Here the two endpoint electric fields come independently from their
physical load laws. The integral uses the **full** ODE magnetic rate:
volume FAC, separating sheets, both free magnetic-potential traces and
both transmission liftings. No finite-time differences or fit to an
endpoint electric field enter this check. On a closed line the two
apex-to-ionosphere integrals enter as minus leg 0 plus leg 1.
The Cartesian defect at the receiving endpoint is the unique vector
with these two covectors and zero component along the local main field.
Thus the test compares the prescribed field with its ideal inductive
mapping, not fields that should differ merely because of geometry.

This tests the two along-line Faraday equations. The remaining
transverse equation still requires a compatible starting-surface
Faraday law and solenoidal magnetic rate; ribbon integration cannot
repair a seed-surface error. Likewise, Ampere's law and solenoidality
of a magnetic reconstruction do not imply these endpoint equations.
Displacement current is not part of this reduced-model test.

The corrected degree-8/12/16 upper-potential histories are the same
trajectories used in the upper-transmission audit. For the cap line
``(angle, apex longitude, leg)=(0.4,0.7,0)``, their maximum endpoint
defects over 0, 1, 5, 20 and 60 seconds are 30.83%, 30.53% and 30.48%.
For the closed line ``(angle, apex longitude)=(0.8,1.3)``, they are
77.91%, 77.92% and 77.92%. These are local relative errors, not global
maximum-error estimates. At degree 16 the absolute error norms are
3.31e-7--4.89e-7 and 1.07e-7--1.71e-7 in :math:`E/(B_*L)` respectively.
The closed endpoint field is smaller, so its larger relative error
must not be confused with a larger absolute error.

Increasing ribbon quadrature from 8 to 12, source quadrature from
16 to 24 and curve segments from 128 to 256 changes the defect by
less than 1.7e-12 on the cap line and 1.8e-13 on the closed line in
these electric units. The chart's angular misalignment with actual
IGRF is below 8.6e-6 on these samples. Independent manufactured tests
check orientation, both transverse components, nonorthogonal labels,
coordinate scaling and joining two reversed legs.

At the initial steady state, :math:`\dot b=0` to solve accuracy, but
the endpoint defects remain 29.11% and 77.65%. This rules out startup,
time-stepping and magnetic-energy quadrature as explanations for that
steady mismatch. A conditional lower-potential solve, holding FAC and
the upper load fixed, changes them only to 29.25% and 76.25% at lower
degree 16. It is a diagnostic control, not a new coupled history.

The current space in those histories has only 23 independent FAC/sheet
coordinates. The smooth-potential refinements did not enlarge it.
There is a direct reason this distinction matters. Where a steady
electric field is curl-free, write :math:`E=-\nabla\Phi`. Integration
by parts on both spheres gives the work of a test magnetic field as

.. math::

   \int_M g_{\rm test}\cdot E_M\,dS
      +\int_I K_{\rm test}\cdot E_I\,dS
    =\int_M\Phi_M j_{r,\rm test}\,dS
      -\int_I\Phi_I j_{r,\rm test}\,dS .

Thus potential test fields check surface curl, while field-aligned
current tests check flux-weighted endpoint voltage differences.
A finite set of current tests can annihilate those voltage moments
without making their transverse derivatives vanish pointwise. The
latter are precisely the steady ribbon defects above. This explains
why refining only the magnetic potentials is not a sufficient
convergence study; it does not prove convergence of the current space.
A coupled steady current-space control therefore tests a different,
necessary direction of refinement; it retains both physical load laws,
global net-current balance and both transmission liftings. No magnetic
energy matrix is required for this static control. Dynamic acceptance
cannot be transferred from a successful static control: it would still
require reassembly of the full magnetic energy, including all cross
terms, a re-solved history, and boundary/interface/volume checks on
that same history.

**Coupled current-space result.** With the lower/upper smooth potential
degrees held at 8/12, increasing both radial and Fourier current orders
from 1 to 2 to 3 gives 23, 54 and 97 independent current coordinates.
The associated bounded cap-potential space is enlarged consistently.
Total independent sizes are 277, 322 and 387. The same 8/24 boundary
rule and source maps are used; the source functions are nested exactly.
The cap off-grid steady defect decreases from 28.86% to 10.70% to 6.95%.
The closed off-grid defect is 77.75%, 50.89%, 59.24%: it does not show
pointwise convergence over this sequence.

The broader area norms confirm that the remaining problem is not just
one unfortunate probe. These are **reused work-grid nodes**, not an
independent quadrature acceptance test:

.. list-table:: Relative steady endpoint mismatch, physical area norm
   :header-rows: 1

   * - Current order
     - Closed region
     - Cap leg 0
     - Cap leg 1
   * - 1
     - 134.71%
     - 37.89%
     - 45.55%
   * - 2
     - 102.49%
     - 6.99%
     - 3.58%
   * - 3
     - 85.90%
     - 4.38%
     - 2.21%

The denominator is the larger area norm of the prescribed and mapped
electric fields, so a difference can exceed 100%. The closed-region
error is distributed over the region, not confined to a single
singular footprint value. It is smaller near the shortest closed
lines and larger toward the separating surface. This supports
improving the closed/interhemispheric current representation; it does
**not** establish its convergence or prove that the boundary model is
mathematically complete. There is no justification for promoting
these static candidates to fully validated dynamic simulations.
The :download:`resolved current-space report
<../validation/igrf_ribbon_audit_2026-10-14/current-resolved-checks.json>`
contains angle-resolved norms and the unmodified off-grid checks.

The :download:`cap-line report
<../validation/igrf_ribbon_audit_2026-10-14/cap-q12-s24.json>`,
:download:`closed-line report
<../validation/igrf_ribbon_audit_2026-10-14/closed-q12-s24.json>` and
:download:`conditional lower control
<../validation/igrf_ribbon_audit_2026-10-14/lower-control-q16.json>`
retain the signed equation terms and input hashes. The checks use a
fixed 2020 IGRF and analytic velocity drive, not MAGE data. The
Alfvén-loaded curved-gap production guard remains in place.

.. _igrf-trace-audit:

Potential energy and footprint transmission audit
--------------------------------------------------

This audit holds the degree-13 IGRF, conductances, impedance and incoming
drive fixed. It changes their finite representation, not the boundary
law. The discrete initial condition is steady, so its nonzero spatial
electric curl cannot be explained by a temporal start-up jump.

**Energy consistency.** For a potential test field
:math:`\mathbf b_p=\nabla\psi_p` in the gap and its regular continuation
:math:`\psi_-` below the ionosphere, magnetic solenoidality gives

.. math::

   H_{p,j} = \int_M \psi_p b_{r,j}\,dS
       -\int_I(\psi_p-\psi_-)b_{r,j}\,dS .

This includes the lower ball. Potential--potential SH entries can be
evaluated exactly by orthogonality; potential--current entries require
only boundary moments. The previous finest volume calculation differed
from these forms by about 0.14% in its smooth potential self block and
1.4% in its cross block (Frobenius relative norms). The audit now uses
the Green form and saves the independently integrated volume difference.
No energy shift, diagonal loading or singular-value cutoff is added.
The current--current energy still uses the full three-component volume
fields and the explicitly projected lower-ball trace.

**Which missing shape matters?** A FAC sheet ending at the ionosphere
creates a jump in its curl-free horizontal current. Smooth, low-degree
potential harmonics cannot represent the compensating current jump.
Rotate that surface Green current by :math:`\widehat r\times` to obtain
a divergence-free sheet current. Its magnetic field is potential on
either side of the sphere and has continuous normal B. The potential
jump kernel is

.. math::

   \chi=-{\log(1-\widehat r\cdot\widehat r')\over4\pi},\qquad
   \psi^+(r)={1\over4\pi}\sum_{\ell\geq1}
       {(a/r)^{\ell+1}P_\ell(\widehat r\cdot\widehat r')\over\ell+1}.

The series is summed analytically and integrated on the **actual IGRF
footprint curves**. It is the divergence-free SECS magnetic kernel with
the opposite amplitude convention, in the audit's units with
:math:`\mu_0=1`; compare `Vanhamäki and Juusola (2020)
<https://doi.org/10.1007/978-3-030-26732-2_2>`_. No narrow ring of discrete
wires, artificial width, shifted evaluation sphere, or high SH cutoff
replaces the curve integral. Tests compare the kernel with Kompe's
SECS formula, with the gradient of its scalar potential, and with the
correct one-sided magnetic jump at the sheet.

Independent cusp amplitudes are a useful approximation-space control
(``--footprint-potentials``), but they do not by themselves enforce the
interface equation. Let :math:`t` run along a footprint and
:math:`m=t\times\widehat r`. With fixed sheet geometry and regular
coefficient histories, :math:`\dot b_r` has no delta-function supported
on that curve. Distributional surface Faraday therefore requires
:math:`[E\cdot t]=0`. If the CF and DF current-jump coefficients are
:math:`\sigma` and :math:`\beta`, the existing resistance tensor gives

.. math::

   R_{tm}\sigma+R_{tt}\beta=0,\qquad
   \beta(v,t)=-{R_{tm}(v)\over R_{tt}(v)}\sigma(v,t).

``--transmission-lifting`` integrates this **spatially varying physical
ratio** into the potential-source profiles. It is not a constant Hall
ratio, a fit to diagnostic residuals, or extra resistivity. The weighted
potential contribution is attached to the corresponding FAC coordinate.
For the resulting fixed embedding :math:`x=T y`, evolution is

.. math::

   (T^THT)\dot y=-T^TDTy-T^Tf d(t).

All magnetic cross terms and boundary work are retained. There are no
additional independently evolved coordinates. The saved state/rate use
expanded magnetic coordinates; ``evolution_coordinates``, ``reduced_A``
and ``reduced_forcing`` identify the actual independent evolution.
This experiment has **fixed** conductances and geometry. Time-dependent
load-dependent coordinates would also require the :math:`\dot T y`
terms; this audit does not implement or imply that extension.

This imposes a necessary lower-footprint condition, not a reconstruction
theorem for the entire gap or its upper termination. A test of the
actual one-sided Green limits shows the remaining tangential-E
difference decreasing as the squared-distance probes approach the
footprint; at the closest pair it is below 0.5% of the unlifted jump.
The algebraic jump coefficient vanishes to floating-point accuracy for
both dipole and IGRF resistance tensors. Curl-free magnetic-field tests
ensure that the lifting does not add volume FAC.

Potential energy, including the footprint fields' infinite harmonic
tails, uses the same Green bilinear form. Between smooth and footprint
potentials the more regular pairing is the continuous footprint scalar
against the smooth normal harmonic. Reciprocal evaluation in the other
direction is saved as an independent quadrature discrepancy. A dipole
ring with analytically known harmonic moments tests this choice.
Changing the lower-ball SH cutoff must not change the energy of a
purely potential enriched space. The reported full SH trace-projection
residual is **not** a discontinuity of the untruncated potential field;
``inner_current_energy_trace_relative`` isolates the remaining projected
current contribution.

**Loaded results and limits.** Boundary quadrature was increased from
order 4 / 12 longitudes to order 8 / 24 longitudes, holding the volume
rule and current functions fixed. On the same finer degree-4 trajectory,
the independent coarser energy/work evaluation differs by 0.122--0.129%
of the sum of absolute energy-rate, loss and input-work terms. This is
only a boundary-quadrature cross-check, **not** a full volume/source
energy uncertainty budget.

Re-solving at potential degrees 2, 4, 6 and 8 does not yield monotonic
off-grid normal-Faraday convergence. The degree-6 lifted history, for
example, has maximum defects of approximately :math:`7.34\,10^{-7}`,
:math:`7.66\,10^{-8}` and :math:`7.06\,10^{-8}` at the closed lower, cap
lower and upper probes, in dimensionless B per second. These remain
failures. Good Ampere checks and an exact discrete energy identity do
not override them. The unlifted and independently enriched controls
are retained to make this comparison inspectable, not to select the
best result separately at each probe.

The :download:`trace-audit report
<../validation/igrf_trace_audit_2026-10-13/report.json>` records the
same-trajectory checks, the failed degree sequence and reproduction
inputs. Remaining requirements are a convergent spatial boundary solve,
separately controlled source/volume/lower-current energy errors, and
volume Faraday and full sheet transmission on that same history. The
native MAGE trajectory and general IGRF ``Simulation`` remain unvalidated.

.. _igrf-grazing-lifting:

Continuous grazing-current transmission
----------------------------------------

The sheet-only lifting above is not the complete lower singular shape.
For the declared cap profile, :math:`\alpha\sim1/\lambda` and the
distance :math:`x` from its ionospheric footprint scales as
:math:`x\sim\lambda^2`. Thus :math:`j_r\sim x^{-1/2}` and current
continuity gives a :math:`\sqrt{x}` cusp in the CF sheet current.
Differentiating the Hall-coupled electric field produces an integrable
:math:`x^{-1/2}` curl. A bounded magnetic rate cannot balance that leading
term pointwise. Smooth, low-degree potential harmonics cannot supply
its compensating current cusp.

The same local equation used for the sheet jump supplies its coefficient:
with :math:`t` tangent to a constant-apex-radius endpoint curve and
:math:`m=t\times\widehat r`, the leading singular part requires

.. math::

   K_t^{\mathrm{sing}}=-{R_{tm}\over R_{tt}}K_m^{\mathrm{sing}}.

``--grazing-lifting`` therefore includes the potential Green integral
of the **continuous cap endpoint density**, weighted by that ratio,
as well as the separating-sheet integral. Away from the footprint this
weight is one explicit choice of a potential lifting, not an additional
boundary condition; the free potential harmonics still represent its
regular remainder. All these potential amplitudes are tied to their
original FAC coordinates. The number of independently evolved variables
is unchanged. The magnetic field remains a gradient in the gap, and the
added ionospheric current is divergence-free. Energy assembly retains
the new potential--current and potential--potential cross terms.
Geometry and conductances are still fixed in this experiment.

An independent dipole calculation tests more than cancellation of an
algebraic coefficient. For axisymmetric currents, set
:math:`\eta_P=1`, :math:`\eta_H=h` and :math:`\beta=h b_{0r}` with
unit background direction :math:`b_0`. The Green lifting rotates the CF
inverse of :math:`\beta j_r`, so its actual electric curl must be

.. math::

   \operatorname{curl}_S E
     =\langle\beta j_r\rangle_S
       -{K_\theta\over a}\partial_\theta\beta.

The mean term is essential: the sphere's scalar Green inverse omits
its monopole. It is not a fitted correction or additional FAC.
At successively closer probes, the unlifted curl grows from 2.34 to
4.76 to 9.84 in these test units. The lifted curl is 0.2643, 0.1903
and 0.1567, agreeing with the independent formula within
:math:`5\,10^{-8}` at quadrature order 24.

This check also identified a quadrature defect. An ordinary Duffy split
in tube angle leaves very thin physical source strips in highly
stretched triangles. The endpoint rule now scales its triangles with
``cos(angle)`` at lower cap endpoints and ``sin(angle)`` at lower
closed endpoints, and grades longitude panels to the transverse span.
It integrates the same complete source measure, without excision,
kernel shifts, finite widths or capped currents. Tests check the full
measure and its first moments, as well as the independent curl identity.
These are local consistency results, not full IGRF acceptance.

**What the work equations enforce.** A separate equation test uses
arbitrary, independently selected state and rate vectors to verify that
the free-potential rows are the Green-weighted surface-Faraday moments
at both spheres:

.. math::

   \int_S Y(\dot b_r+\operatorname{curl}_S E)\,dS
     =\int_S Y\dot b_r\,dS
       -\int_S(\widehat r\times\nabla_S Y)\cdot E\,dS.

It includes the lower-ball term, both orientations and the upper drive.
Only the retained test functions are enforced. Vanishing discrete work
residuals therefore do not imply that the independently reconstructed
pointwise curl agrees with the ODE's magnetic rate.

**Re-solved histories.** At fixed current space and boundary quadrature,
the maximum off-grid defects over all five times are:

.. list-table:: Normal Faraday defects (dimensionless B per second)
   :header-rows: 1

   * - Potential degree
     - Lower closed
     - Lower cap
     - Upper cap
   * - 2
     - 1.684e-7
     - 2.010e-7
     - 4.570e-7
   * - 4
     - 2.422e-7
     - 2.539e-7
     - 1.294e-7
   * - 6
     - 1.236e-7
     - 1.498e-7
     - 8.498e-8
   * - 8
     - 1.034e-7
     - 1.015e-7
     - 1.009e-7

At degree 8, the two lower defects are about 6.6 and 5.7 times smaller
than in the sheet-only lifting. Nevertheless they remain substantial:
the peak normal rates at these three probes are 1.281e-7, 1.940e-8 and
3.592e-8. The initial state is discretely steady and also has nonzero
off-grid curl. These are failed acceptance checks, not a start-up time
difference or evidence of uniform convergence.

A controlled re-solve integrating only the smooth potential--potential
work block and its forcing on finer rules (16/48 and 24/72 instead of
8/24) changes these defects little. That rules out the smooth self-work
quadrature as the principal remaining error in this comparison. It does
not rule out current-field quadrature, the finite current/potential
spaces, upper singular shapes or incomplete electric reconstruction.

These trials hold the earlier raw magnetic current tables fixed, while
recomputing the lower loads and adding the continuous cap potentials.
Their order-32 off-grid checks use fresh current integrals with the
graded endpoint rule. This deliberate separation is documented in the
saved tables; it is not a completed source/volume uncertainty budget.

On the **same degree-8 history**, an independent coarser boundary
assembly gives an energy/work discrepancy of 0.137--0.145% of
:math:`|\dot U|+|P_{\rm load}|+|P_{\rm drive}|`. The complete magnetic
cross terms are included. The volume rule is held fixed, so this is
not a bound on total energy error. Re-solving with that coarser boundary
assembly changes the history by 4.99--5.24% in the fine energy norm;
the small scalar energy defect must not be mistaken for a fully
converged trajectory.

Fresh off-grid volume-current checks on the degree-8 history have
relative defects below 6e-6, using each probe's peak current (or current
rate) over the trajectory as its scale. Reapplying the previously
independently integrated finite-area Ampere operators to that history
gives defects below 0.029% on the same normalization. Potential-field
circulation is zero analytically, including the new cap lifting; this
reuse does not claim a new numerical potential-contour or source-rule
convergence study.

The :download:`grazing-audit report
<../validation/igrf_grazing_audit_2026-10-14/report.json>` records all
degrees, the same-history checks, the provenance of reused current
tables, the smooth-work controls and reproduction commands. The model
remains experimental. The unresolved checks include upper normal
Faraday, independently controlled source/volume/lower-ball energy,
and the full volume-electric/interface reconstruction.

.. _igrf-curve-quadrature:

Integrating along the FAC curves first
--------------------------------------

The three-dimensional Duffy rule can miss a narrow, slanted kernel ridge
near an upper tangency. ``curve_current_field`` instead integrates each
traced curve before integrating across the continuous family of curves.
For endpoint displacements :math:`\mathbf R_0,\mathbf R_1` from a straight
segment to the observation, with :math:`\rho_i=|\mathbf R_i|`,

.. math::

   \int_{\rm segment}{d\mathbf X\times(\mathbf x-\mathbf X)
                         \over |\mathbf x-\mathbf X|^3}
   ={(\mathbf R_0\times\mathbf R_1)(\rho_0+\rho_1)
       \over \rho_0\rho_1(\rho_0\rho_1+\mathbf R_0\cdot\mathbf R_1)}.

This exact segment formula supplies a polygonal quadrature of the
**same traced IGRF curves**. Segment refinement is checked separately
from the transverse integration order and geometry interpolation.
Transverse current profiles remain continuous, including the declared
grazing singularity. This is not a model of discrete wires, radial
conducting field lines, a modified current profile or an added dynamical
state. Endpoint Green contributions are unchanged. The integral is
precomputed as a magnetic map and reused during evolution.

At the demanding actual-IGRF upper probe :math:`\lambda=0.03`, twelve
independent cap/radial/Fourier columns are compared with a fresh adaptive
volume integral on identical geometry and at the identical point.
Maximum relative disagreements across the columns are:

.. list-table:: Near-tangency current integral
   :header-rows: 1

   * - Transverse order
     - Segments per interval
     - Maximum relative disagreement
   * - 12
     - 128
     - 8.47e-4
   * - 24
     - 128
     - 6.39e-6
   * - 36
     - 128
     - 6.32e-6
   * - 36
     - 256
     - 1.82e-6

The order-48 volume Duffy rule differs by 0.269 at this same probe.
The order-24 curve calculation took about 1.4 s versus 276 s for the
adaptive comparison in this run; these are observed timings, not a
general speed guarantee. Adaptive estimates are not exact error bounds.
An independent constant-alpha IGRF solution also converges: its relative
field errors at orders 12, 24 and 36 are 8.75e-6, 6.67e-7 and 7.86e-8.
Analytic dipole tests additionally cover both spheres, the gap interior,
independent half-cap currents, and recovery of the curved volume current
by differentiating the reconstructed magnetic field.

**Controlled loaded re-solves.** Replacing only the upper magnetic
current integrals in the degree-8 grazing-lifted history changes that
history by at most 0.0571% in its original energy norm. Orders 16 and 24
of the new integral then differ by less than 4.92e-7 in relative energy
norm. Applying the order-16 energy/work operators to the order-24
trajectory gives a relative defect below 6.57e-8. These comparisons
retain all magnetic cross terms. They hold the volume, lower sphere,
potential/current spaces and observation quadrature fixed, so they are
**not** a complete energy uncertainty budget.

The three off-grid normal-Faraday defects remain approximately
1.037e-7, 1.018e-7 and 1.020e-7 (closed lower, cap lower, upper), compared
with 1.034e-7, 1.015e-7 and 1.009e-7 before this replacement. Those are
failed acceptance checks, not evidence that the model has converged.
The new integral repairs a genuine magnetic reconstruction weakness
and makes further refinement cheaper, but does not repair the remaining
strong electric equations. Their finite representation and boundary
integration still need independent investigation.

Replacing the lower magnetic integrals separately changes the dynamic
history by at most 3.80e-6 in relative energy norm and leaves the steady
state unchanged to roundoff. This is expected for the direct lower
current law: magnetic reconstruction affects storage, but not its
already independently constructed steady surface-current load.
Combining both refined boundary maps and re-solving gives the same
failed Faraday conclusion. On that **combined trajectory**, the
previously independently integrated finite-area current-contour maps
give defects below 0.0283%, and the independent coarse boundary
energy/work assembly gives 0.146--0.155%. These retain their stated
quadrature limitations; the contour maps were reused, not recomputed
with the new curve rule, and the volume energy samples remain fixed.

The focused 67-test suite passes, including independent magnetic
derivatives and the analytic grazing controls. Passing these component
tests does not override the failed loaded-model Faraday checks.

The :download:`curve-quadrature report
<../validation/igrf_curve_audit_2026-10-14/report.json>` and its executable
controls retain the same-trajectory comparisons and provenance. The
enabled Simulation model has not been changed by this audit.

.. _igrf-boundary-work:

Separating boundary work from potential resolution
---------------------------------------------------

At a steady initial state, normal Faraday requires
:math:`\operatorname{curl}_S E=0`. Its weak spherical moments are

.. math::

   \int_S Y_{\ell m}\operatorname{curl}_S E\,dS
      =-\int_S(\widehat r\times\nabla_S Y_{\ell m})\cdot E\,dS .

This identity tests spatial curl without time differencing. It includes
distributional curl at a footprint rather than silently discarding a
jump. The original degree-8 solution satisfies its retained moments to
roundoff on its assembly quadrature, but this does not constrain higher
moments or establish pointwise Faraday.

``check_igrf_boundary_work.py`` refines the entire lower integral
:math:`D_I=\int K_{\rm test}\cdot R K\,dS`, including all
current--potential cross terms. It uses the direct continuous-source
surface loads, not a projection of their magnetic field. The upper
work, full magnetic energy, current and potential spaces, and driving
remain fixed. Each refined work matrix is used in a fresh steady and
dynamic solve; the independent spatial probes are then applied to that
same history. Stored magnetic samples retain their original quadrature
and are not relabelled as finer energy data.

``check_igrf_lower_space.py`` supplies a distinct, conditional test:
hold the original steady FAC and its transmission lifting fixed, and
solve only for a smooth divergence-free lower current,

.. math::

   K=K_{\rm FAC}+K_{\rm lift}+\widehat r\times\nabla_\Omega\psi,
   \qquad
   \int_S(\widehat r\times\nabla_\Omega Y)\cdot R K\,dS=0.

Varying the degree of :math:`\psi` isolates the potential approximation
without changing FAC, resistivity, input, or magnetic reconstruction.
These conditional solutions are **not new gap trajectories**. The Hall
term is retained in the general linear solve; no penalty or singular-value
truncation is introduced. Independent manufactured tests check the Hall
sign, harmonic normalization, radius factors and potential recovery.

**Controlled results.** Refining the lower surface rule from 8/24
(transverse order/longitudes) to 12/36 and 16/48 changes the complete
trajectory by at most 0.0387% in energy norm. The latter two trajectories
differ by less than 0.00177%. The strong Faraday residual remains near
1e-7 at the same three boundary probes. Lower work quadrature is therefore
not the principal source of that residual in this comparison. Source
order is held at 16: spot checks against order 32 find discrepancies up to
0.46% very close to a footprint, so this is not a uniform source-error
bound or complete quadrature validation.

Increasing only the conditional smooth potential degree from 8 to 16
reduces the original two steady curl probes from about 7.03e-8/6.40e-8
to 3.73e-9/2.53e-9. However, sixteen additional probes reveal defects
up to 1.52e-7 near the separating footprint. The attractive improvement
at two points does **not** establish broad convergence. The probes
include both hemispheres and both closed/cap regions, away from the
singular curves; they do not constitute uniform-norm validation.

**A less restrictive potential space.** Write a cap's transverse
coordinate as :math:`t=\sqrt{1-R/u}`. Its source profiles contain
:math:`P_p(2t-1)/t`. The leading interface condition fixes the residue
:math:`\sum_p(-1)^p a_p`, not every :math:`a_p`. In particular,

.. math::

   {P_p(2t-1)-(-1)^p\over t}

is bounded as :math:`t\to0`; for :math:`p=1` it is exactly 2.
``check_igrf_regular_cap.py`` retains these independent potential
combinations while leaving the singular residue tied to FAC. In this
degree-1, longitude-order-1 experiment that adds only six coordinates
(183 to 189). It reuses the existing Green magnetic maps, adds no
volume current or exterior state, and changes no boundary law. The
sheet-jump constraints remain unchanged. The old fully tied lifting
was admissible, but unnecessarily restrictive at a small finite degree.

The old potential Green quadrature gives a negative energy eigenvalue
(-1.84e-4) on this enlarged space. It must not be used for evolution.
Refining the potential pairings on the actual lower surface restores
positive energy, with minimum eigenvalues 1.24e-5 and 1.36e-5 on the
12/36 and 16/48 rules. No eigenvalue shift, truncation or diagonal
regularization is applied. Current-containing energy entries, including
their cross terms, are retained and still need their own uncertainty
study; positivity alone is not an accuracy test.

Fresh steady and dynamic re-solves then give the following maximum
normal-Faraday residuals over the same five output times (in B*/s):

.. list-table:: Same-trajectory boundary checks
   :header-rows: 1

   * - Representation
     - Lower closed
     - Lower cap
     - Upper cap
   * - Original space, refined lower work
     - 1.047e-7
     - 1.019e-7
     - 1.020e-7
   * - Six bounded cap potentials, refined potential energy
     - 2.697e-8
     - 8.526e-9
     - 1.032e-7

The enriched trajectory differs by less than 0.00225% between the
12/36 and 16/48 rules. Applying the coarser complete operators to the
finer trajectory gives an energy/work discrepancy below 5.69e-8 of
:math:`|\dot U|+|P_{\rm load}|+|P_{\rm drive}|`. This controls only the
changed quadrature blocks. Reapplied independent finite-area current
operators give defects below 0.0280% on that same trajectory; the tested
volume-current defects remain below 5.14e-6 of each probe's peak current.
These magnetic/current maps are reused, not newly integrated here.

Eighteen broader steady lower probes on the enriched history have a
maximum curl residual of 4.81e-8. **The model is still not accepted**:
upper Faraday remains unresolved, the broader lower checks are not yet
converged, and full volume-electric/interface reconstruction and energy
uncertainty remain incomplete. The useful result is a physically
admissible, small-space improvement with an identified quadrature repair,
not permission to enable the new curved-gap mode in ``Simulation``.

The :download:`boundary-work report
<../validation/igrf_work_audit_2026-10-14/report.json>` records the
controlled and enriched histories, broader probes, same-trajectory
energy/current checks, and source hashes. The accompanying executable
scripts reproduce the saved controls.

.. _igrf-upper-transmission:

Upper work, potential space and grazing transmission
----------------------------------------------------

The ``igrf_upper_work_audit_2026-10-14`` bundle first isolates integration
from representation. Increasing the upper observation rule from 12/36 to
16/48 changes the 189-state trajectory by only 0.000263% in energy norm,
yet the largest of sixteen off-grid upper normal-Faraday residuals stays
near 7.60e-7 B*/s. A harder source integration and a halved spatial
difference step change the first near-grazing residual by only 3.01e-12.
That defect is already present at the discrete steady initial state.
Neither time stepping nor this integration error explains it.

Adding regular solid harmonics through degrees 12 and 16 retains all old
states and all energy/work cross terms, but increases that worst residual
to 8.60e-7 and 9.71e-7. This failed smooth enrichment is retained as a
control. The original, more distant upper probe improves while the
broader check fails; selecting only that probe would be misleading.

**The missing interface shape.** At the upper grazing curve define
:math:`t` along the curve, :math:`n` outward radial, and
:math:`m=t\times n`. In a dipole :math:`B_0\cdot t=0`; generally not in
IGRF. Write :math:`\eta=(B_0\cdot t)/(B_0\cdot m)` and let
:math:`\lambda` be outward line-current density where a separating sheet
terminates. Ampere fixes the curve-tangential magnetic jump. At grazing,
the passive impedance has tangential form
:math:`Z=(v_A/L)(I-\widehat B_0\widehat B_0^T)` in the audit units.
Distributional Faraday, with no delta-function normal magnetic field,
requires

.. math::

   [b_t]=\lambda t+\beta m,\qquad
   [E\cdot t]=0
   \quad\Longrightarrow\quad \beta=-\eta\lambda.

The existing particular Biot--Savart field already contributes
:math:`\beta_{\rm particular}=-\eta\lambda/2`. This half is important:
it follows from the local tangent half-sheet plus its mathematical radial
return, not a fitted factor. A separate, elementary half-plane integral
tests it. Adding the full required jump would double-count this part;
the early ``grazing-*`` controls did precisely that and are **rejected**.
The corrected, re-solved histories are named ``transmission-*``.

The remaining half is supplied by a regular harmonic potential in the
whole ball. Its boundary trace is the inverse surface-Laplacian kernel
:math:`-\log(1-n\cdot n')/(4\pi)`, integrated continuously along the
actual grazing curve with source density :math:`\eta\lambda/2`.
Its harmonic continuation is summed analytically, not cut off at a large
SH degree. The surface potential has a cusp; its normal magnetic trace
may be logarithmic. It adds no volume current and continues unchanged
through the ionosphere, hence adds no lower sheet current. The source
uses the existing difference of the two terminating sheet amplitudes.
There is no extra state, conductor, exterior plasma, smoothing length,
or changed impedance. The radial return remains only a Green-inverse
construction, not a radial conducting field line.

For each potential field :math:`b_L=\nabla\psi_L`, full magnetic-energy
cross terms, including the lower ball, are computed by

.. math::

   H_{L,j}=\int_M\psi_L b_{r,j}\,dS.

With the fixed amplitude map :math:`S`, the update is
:math:`H\mapsto H+S^TC+C^TS+S^TH_{LL}S`. The upper work and forcing
are recomputed from the total field before solving. No post-processing
correction is applied to an old trajectory. Current-containing entries
of the old energy matrix retain their previous uncertainty.

**Same-trajectory results.** All runs use the fixed degree-13 IGRF,
fixed conductances and the same analytic velocity drive, not MAGE data.
They start at their own steady state and evolve at 0, 1, 5, 20 and
60 seconds. On the 16/48 observation rule:

.. list-table:: Largest normal-Faraday residual on sixteen upper probes
   :header-rows: 1

   * - Smooth potential degree
     - Without upper transmission
     - With upper transmission (B*/s)
   * - 8
     - 7.60e-7
     - 2.30e-7
   * - 12
     - 8.60e-7
     - 1.30e-7
   * - 16
     - 9.71e-7
     - 8.59e-8

At degree 8, the tested two-sided tangential-E difference at 60 seconds
decreases from 2.10e-8 to 8.17e-9 as the curve offset decreases from
0.08 to 0.01, in the audit's units of :math:`E/(B_*L)`.
Without transmission it instead grows toward a nonzero
limit (2.59e-7 at 0.01). These are finite-distance limits, not a claim of
uniform pointwise accuracy at the singular curve.

On the degree-16 trajectory, the original lower closed/cap probes give
2.64e-8 and 7.78e-9 B*/s. Reapplied independent finite-area current
checks remain below 0.0280% of peak current, and tested volume-current
defects remain below 5.10e-6 of peak current. The potential lift has zero
closed-loop magnetic circulation. Increasing the upper work rule from
12/36 to 16/48 changes that trajectory by 0.0247% in energy norm and
gives an energy/work discrepancy below 2.31e-8 on the same fine history.
This controls the changed blocks, **not the entire energy uncertainty**.

The residual sequence is now useful convergence evidence, but not an
acceptance endpoint. Individual probes are not all monotone, the worst
degree-16 upper error differs by about 6% between the two work rules,
and full volume-electric/interface reconstruction remains unverified.
Independent source/stencil refinements at the two near-grazing probes
change the degree-16 defects by at most 3.03e-12 and 1.52e-10 B*/s;
these remain spot checks rather than a uniform error bound.
Do not enable the production Alfvén-loaded IGRF mode on these results.
The :download:`upper-control report
<../validation/igrf_upper_work_audit_2026-10-14/report.json>` and
:download:`transmission report
<../validation/igrf_upper_work_audit_2026-10-14/transmission-report.json>`
retain the complete trajectories, checks, comparisons and source hashes.

.. _igrf-source-loaded:

Current source-space loaded experiment
---------------------------------------

``scripts/tools/check_igrf_source_solve.py`` now connects the continuous
volume FAC inverse, both complete separating half-sheet fields, the two
free potential traces, and the physical boundary laws. It assembles
and solves the **full** magnetic-energy system, rather than summing
independent current self-energies. All fields use the actual fixed IGRF
chart; the sheet is extracted from that chart without another trace or
fit. Its analytic coordinate Jacobian supplies area and volume measures.

For complete magnetic columns :math:`\mathbf b_i` and total inner-normal
Schmidt coefficients :math:`q_{ni}`, the dimensionless energy matrix is

.. math::

   H_{ij} = \int_{a<r<R}\mathbf b_i\cdot\mathbf b_j\,dV
     + a^3\sum_n {4\pi\over n(2n+1)}q_{ni}q_{nj}.

Thus :math:`U=\mathbf x^T H\mathbf x/2` retains volume--volume,
volume--sheet, sheet--sheet and current--potential cross terms. The
lower term is the regular potential ball, **not** the energy of the
mathematical radial current continuations. Joules require the common
factor :math:`B_*^2L^3/\mu_0`. Electric columns use units
:math:`B_*L/{\rm s}`, so their dimensionless curl is directly comparable
with the magnetic rate per second. The work system is

.. math::

   H\dot{\mathbf x}=-D\mathbf x-\mathbf f d(t),\qquad
   D_{ij}=\int_I\mathbf K_i\cdot\mathbf E_{I,j}\,dS
       +\int_M\mathbf g_i\cdot\mathbf E_{M,j}\,dS.

The first experiment has 39 coordinates: 23 globally balanced current
coordinates and 16 free degree-2 potential-trace coordinates. The current
functions have radial degree 1 and apex-longitude order 1, including the
uncapped grazing profiles and both independent half sheets. There is
one explicit net-current constraint, no SVD truncation, no spectral
cutoff of the gap current field, and no new magnetospheric state.
The existing Pedersen/Hall and full tangential impedance laws are used
with the prescribed azimuthal electric drive. This is not a native MAGE
input run.

The lower non-harmonic current trace is explicitly projected to degree
4 **for the lower-ball energy**. The free potential traces are known
analytically and are **not** re-projected. The final lower sheet-current
load avoids this projection altogether. For the chosen particular
current inverse, removing the lower toroidal return field leaves the
regular potential continuation. The resulting curl-free sheet current
is determined directly by FAC continuity:

.. math::

   \operatorname{div}_S\mathbf K_{\rm cf}=-j_r,\qquad
   \mathbf K_{\rm cf}=-a\nabla_\Omega\Delta_\Omega^{-1}j_r,
   \qquad G(\gamma)={\log(1-\cos\gamma)\over4\pi}.

The surface Green integral uses the actual endpoint current flux,
including both separating-sheet endpoints. This changes neither the
gap current nor the physical boundary law. No radial conducting field
lines or magnetic-field offset are introduced. Independent degree-1
inverse-Laplacian and composite dipole controls check its sign and
normalization. The earlier subtraction of a projected lower magnetic
field remains an explicitly selected ``--lower-current projected``
control, not an automatic fallback. The default is ``direct``.

The remaining reported normal-trace defect measures the projected
lower-ball continuation against the full gap field. This defect is not
removed by using an exact current-continuity law for the boundary load.

The two completed quadrature levels use 288/768 volume points,
96/192 lower points and 48/96 upper points, and current-source Duffy
orders 12/16. Geometry is held fixed at angular degree 20, along-line
degree 16 and 40 apex longitudes. The initial condition is the
**discrete** steady solution; it is not assumed to be an exact steady
solution of the spatial boundary problem. The same exponential drive
and energy-coordinate exponential integration are used at both levels.

The resulting evidence does not justify acceptance:

* The discrete work residual is at roundoff, as expected from the
  assembled ODE. Evaluating the coarse history with the finer energy
  and work matrices gives a relative balance defect of about 0.98%,
  normalized by the sum of the absolute energy-rate, loss and drive
  terms.
  Re-solving changes the history by 2.56--2.69% in the finer energy
  norm. Two levels do not establish a complete error budget.
* The finer 39-coordinate solution's lower normal-trace mismatch is
  1.38--1.42%, down from 1.59--1.60% in the corrected coarse solve.
* Independent normal Faraday remains badly violated. At the finer
  solution's closed-region lower probe, the steady magnetic rate is
  zero but the boundary electric curl is about :math:`8.79\,10^{-8}`
  in dimensionless field per second. During the drive, the defect is
  :math:`7.75\,10^{-8}` to :math:`1.09\,10^{-7}`, versus magnetic
  normal rates of order :math:`10^{-8}`. Other boundary probes also
  fail. This cannot be attributed to a temporal start-up jump or to
  finite differencing of the time history.
* Increasing only the potential degree to 3/4 (53/71 coordinates) does
  not improve those off-grid residuals consistently. The degree-4
  re-solve with the direct current load also fails. This is not
  convergence evidence and is not adopted as a fix.

The off-grid checks use saved ODE rates and freshly reconstructed
magnetic/electric fields. Fourth-order **spatial** differences are only
diagnostics, not the simulation discretization. An independent analytic
vector-potential control verifies the Faraday diagnostic; an analytic
dipole circulation control verifies that finite-area Ampere includes
both volume and delta-sheet currents. Reusable probe columns permit
checking another trajectory without changing the diagnostic fields.

A separate numerical failure was isolated and fixed in the sheet
integral. Equal-radius observations produced nearly coincident artificial
integration breakpoints. The curve integrator exhausted 10,000
subdivisions, although an independent one-dimensional integration
agreed to approximately :math:`2.4\,10^{-10}`. Observation points are
strictly off the sheet, so the smooth curve integrand requires no such
singular breakpoints. Removing them retains vectorized adaptive
integration and its tolerances; it neither moves evaluation points nor
softens a source. A scalar ``quad_vec`` control also agreed but was
substantially slower. The final implementation does not switch between
algorithms or silently accept a failed integral.

The :download:`same-trajectory report
<../validation/igrf_source_solve_2026-10-13/report.json>` identifies the
selected direct-load 39-coordinate history, its independent boundary
and volume checks, finite-area currents on both half sheets, and an
independent energy/work evaluation **of that same history**. It includes
hashes of the saved arrays and numerical records. The finer source-order
32 interface check retains both volume and sheet contributions; narrower
loops are not treated as a source-resolution refinement. The order-24
and order-32 records are retained separately rather than claiming
uniform convergence from the better of them.

The corresponding :download:`source overlay
<../validation/igrf_source_solve_2026-10-13/sources.tar.gz>` contains the
changed audit modules and tests. Its predecessor is the singular-tube
source snapshot described below. Reproduce the current path with:

.. code-block:: bash

   PYTHONPATH=.:src:../kompe/src python scripts/tools/check_igrf_source_solve.py \
       --geometry /tmp/igrf-source-geometry.npz --order 3 --longitudes 8 \
       --source-order 12 --output /tmp/igrf-coarse.json
   PYTHONPATH=.:src:../kompe/src python scripts/tools/check_igrf_source_solve.py \
       --geometry /tmp/igrf-source-geometry.npz --order 4 --longitudes 12 \
       --source-order 16 --reference /tmp/igrf-coarse.json \
       --output /tmp/igrf-fine.json
   PYTHONPATH=.:src:../kompe/src python scripts/tools/check_igrf_source_solve.py \
       --geometry /tmp/igrf-source-geometry.npz --check-history /tmp/igrf-fine.json \
       --source-order 32 --output /tmp/igrf-check.json
   PYTHONPATH=.:src:../kompe/src python scripts/tools/check_igrf_source_solve.py \
       --geometry /tmp/igrf-source-geometry.npz --check-history /tmp/igrf-fine.json \
       --interfaces-only --source-order 32 --output /tmp/igrf-interfaces.json

Current-field tables are checkpointed before sheet quadrature and can
be reused for a changed potential space with ``--reuse-fields``. Probe
operators can similarly be reused for another history with
``--reuse-probes``. These reuse the actual numerical fields; they do not
silently reconstruct a different source or change a failed tolerance.

**What remains:** a demonstrably converged spatial boundary solve,
independent energy/source/trace uncertainty controls on that same
trajectory, and distributional electric transmission plus full volume
Faraday checks. Better magnetic/current reconstruction is necessary
but not sufficient. Neither low algebraic residuals nor accurate
current circulation establish these remaining conditions. General
curved ``Simulation`` evolution remains disabled.

What is tested
--------------

The background is the complete degree/order-13, 2020 IGRF in geographic
coordinates. Its reference radius is 6371.2 km. The sheet is at 6500 km
and the upper sphere at 9556.8 km. The background and field-line chart
remain fixed throughout the linearized evolution.

For a Cartesian rotation axis :math:`\mathbf e_k`, write

.. math::

   \mathbf v_k=\mathbf e_k\times\mathbf r,\qquad
   \mathcal E_k=-\mathbf v_k\times\mathbf B_0,\qquad
   \mathbf b_k=\mathbf e_k\times\mathbf B_0
      -(\mathbf v_k\cdot\nabla)\mathbf B_0.

Here :math:`\mathbf v_k` is displacement per unit angle, not an imposed
magnetospheric flow. The electric columns :math:`\mathcal E_k` multiply
angular rates. Rotation preserves the potential-field structure, so

.. math::

   \nabla\times\mathcal E_k=-\mathbf b_k,\qquad
   \mathcal E_k\cdot\mathbf B_0=0,\qquad
   \nabla\times\mathbf b_k=0,\qquad
   \nabla\cdot\mathbf b_k=0.

The fourth magnetic mode carries current:

.. math::

   \mathbf b_J={1\over L}\sum_{n=1}^{13}
                 {\mathbf r\times\mathbf B_n\over n},\qquad
   \nabla\times\mathbf b_J={\mathbf B_0\over L},\qquad
   \nabla\cdot\mathbf b_J=0,\qquad L=6371.2\ {\rm km}.

Thus :math:`\mathbf b=\sum_k a_k(t)\mathbf b_k+\beta\mathbf b_J`
has field-aligned current :math:`\mathbf j=\beta\mathbf B_0/(\mu_0L)`.
The manufactured history changes all three :math:`a_k`, but keeps a
nonzero :math:`\beta` **constant**. The numerical state retains beta;
the coupled solve must recover its zero rate without imposing that rate.
This is a four-coordinate exact test space, not a general representation
of all IGRF-aligned currents.

The field below the sheet is regular and potential, with the same normal
trace. Its magnetic energy is included. Both bounding normal traces
evolve; neither is clamped to a reference. The prescribed sheet forcing
and upper drive are calculated from the analytic fields:

.. math::

   \mathbf E_{\rm forcing}=\mathbf E_{I,t}-R\mathbf K,\qquad
   \mathbf e_{\rm drive}=\mathbf E_{M,t}-Z\mathbf g,\qquad
   \mathbf g=-\mathbf n\times\mathbf b/\mu_0.

These are manufactured electric data, not a native MAGE or horizontal-wind
scenario. They do not use the solved magnetic rate. Sheet conductances
vary spatially and include Hall response; the upper sphere uses the
existing full tangential impedance, density 2e-18 kg/m³ and Boris speed
1e6 m/s. No new physical closure, regularization or smoothing is introduced.

Independent checks and results
------------------------------

The :download:`numerical report
<../validation/igrf_manufactured_evolution_2026-10-13.json>` records signed
local equation terms, source hashes, IGRF coefficients, dependency versions
and commands. Its ``full_model_accepted`` remains false. The corresponding
:download:`source snapshot
<../validation/igrf_manufactured_evolution_sources_2026-10-13.tar.gz>`
preserves the uncommitted diagnostic and numerical sources.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Check
     - Result
   * - Coupled boundary-work solve
     - Relative magnetic-rate error below 3e-15 on the degree-24
       quadrature. Removing the upper drive produces a 16% error.
   * - Local equations at both boundaries and inside the gap
     - Independent fourth-order Cartesian differences give relative
       Faraday error 1.26e-11, Ampere error 6.85e-11 and divergence
       error 7.13e-11. A deliberately 30% wrong rate is detected.
   * - Independent magnetic energy
     - Positive volume quadrature, including the lower ball and all
       cross terms, agrees with analytic energy to 2e-15 in normalized
       matrix entries after radial refinement.
   * - Actual IGRF ribbon mapping
     - The solved rate maps to independently known endpoint E on
       northern/southern upper and conjugate paths. Maximum relative
       error 1.16e-7; halving transverse differences quarters the error.
   * - General radial-current reconstruction
     - In a separate reconstruction check, 4 to 32 radial cells reduce
       field error from 1.19e-6 to 1.23e-10 and independently differentiated
       current error from 1.93e-5 to 3.88e-8. This is not a coupled run
       with arbitrary evolving alpha.
   * - Time evolution and input events
     - Starting from a manufactured steady state, two ramps have an
       electric-field step at 2.4 s and continuous magnetic state.
       Exponential stepping with midpoint-held external data gives
       relative state errors 4.27e-4, 1.07e-4 and 2.67e-5 at input-hold
       intervals 0.8, 0.4 and 0.2 s. These are input-hold errors, not
       truncation errors of the matrix exponential.

State and rate comparisons use the full magnetic-energy norm
:math:`\sqrt{x^T Hx}`, with fixed reference scales. They do not normalize
each error by an independently shrinking or nearly zero current rate.
The work compiler is also tested on NumPy and JAX, including JIT application.

A quadrature issue that manufacturing can hide
--------------------------------------------------

Matching manufactured forcing can cancel an error in the load quadrature.
The load matrix therefore needs a separate refinement check. Its impedance
contains :math:`|\widehat{\mathbf B}_0\cdot\mathbf n|`, which is nonsmooth
at the actual IGRF grazing curve, not at a geographic or dipole equator.

The diagnostic now splits the latitude quadrature at the actual
:math:`B_{0r}=0` root for each geographic longitude. This changes only the
integration rule. Magnetic modes remain global; it does not introduce
independent longitude sectors, new states or a smoothed boundary law.
The fixed snapshot has one crossing per longitude; this specialized rule
is not a general topology finder for arbitrary backgrounds.

Latitude orders 16/24/32 and longitude counts 33/49/65 are refined
independently. Their summed empirical uncertainty in the energy-scaled
load matrix is 4.13e-6, below the declared 1e-4 target. The finest rule
has 4160 points. Unsplit degree-32 quadrature differs from it by 2.67e-4.
The empirical uncertainty is the sum of each control's largest of its
two successive changes; it is not a rigorous error bound.

Nonuniform currents and the actual separating surface
------------------------------------------------------------

The next audit, ``scripts/tools/check_igrf_currents.py``, constructs
local field-line charts at the actual IGRF grazing curve. It tests
**prescribed nonuniform current histories**, not yet a current history
selected by the ionospheric and upper loads. Geometry is prepared once;
ordinary ``LinearMap`` objects then apply the sampled current and jump
columns to states and rates on NumPy or JAX. No new simulation class,
regularization, or smoothing of the separator is introduced.

Let :math:`u` be the radius of a line's local radial maximum and
:math:`v` its geographic longitude **at that maximum**. Longitude is
not held fixed along the line. For this fixed IGRF snapshot near the
upper sphere, the separator is :math:`u=R_M`. Tracing uses arc length,
without dividing by :math:`B_{0r}` at the apex. Both separator legs
end on the ionosphere. Lines just below it are conjugate; lines just
above it have two separate cap segments inside the shell.

The small continuation above the upper sphere labels neighbouring
lines geometrically. It is not an exterior-response model, and none
of its length is included in the gap integrals. This local chart is
not a general atlas for polar lines, nulls, or multiple-apex fields.

For the chart :math:`\mathbf X(u,v,s)`, define

.. math::

   F(u,v)=\mathbf B_0\cdot(\mathbf X_u\times\mathbf X_v),\qquad
   \mathbf B_0=F\,\nabla u\times\nabla v.

The first quantity is constant along each line. Therefore
:math:`\mathbf j=\alpha(u,v,t)\mathbf B_0` and its time derivative
are field aligned and divergence free. A finite jump of alpha across
the magnetic separator adds no delta current: the distributional
divergence term is :math:`\mathbf n\cdot[\mathbf j]=0`.

A true separating current sheet is a distinct source,
:math:`\sigma(v,t)\mathbf B_0\delta(u-R_M)`. In physical units its
surface current and necessary magnetic jump are

.. math::

   \mathbf K_S={\sigma\mathbf B_0\over|\nabla u|},\qquad
   [\mathbf b]=\mu_0\sigma F
           (I-\mathbf n\mathbf n^T)\nabla v,

   \mathbf n\times[\mathbf b]=\mu_0\mathbf K_S,\qquad
   \mathbf n\cdot[\mathbf b]=0.

The audit uses reference-radius and magnetic-field units, so its
dimensionless jump formulas omit mu0. The tangent projection above
defines the required **interface jump**; it is not a local correction
to apply to a volume magnetic field. For nonorthogonal IGRF labels,
the unprojected Ampere primitive :math:`\sigma F\nabla v` has an
unphysical normal jump. Its relative size reaches 0.22 on the tested
charts and does not disappear under refinement. A global reconstruction
must remove this defect through a consistent solenoidal continuation,
not by declaring the primitive to be the magnetic solution.

Two further constraints are explicit:

* Local divergence freedom equates current flux through the two
  bounding spheres but does not make either flux zero. A curl-generated
  magnetic field requires zero net current through each sphere. The
  audit returns the signed current-balance row for independent cap
  amplitudes; it neither silently subtracts a mean nor relies on a
  pseudoinverse to impose this physical restriction.
* Unequal sheet amplitudes on legs meeting at the grazing curve leave
  an endpoint current there. Setting pointwise :math:`B_{0r}=0` does
  not dispose of it: the correct flux uses the sheet's conormal. The
  geometric benchmark shares the two sheet amplitudes and has no
  boundary line source. More general half-sheet states require an
  explicitly checked distributional boundary-current trace, not an
  automatic equality constraint on the two states.

A local analytic counterexample guards against that last overconstraint.
In normalized coordinates take a gap :math:`z<0` with the potential
background :math:`\mathbf B_0=(1-2z,0,-2x)` and invariant
:math:`u=z-z^2+x^2`. Its separator :math:`u=0` grazes :math:`z=0`.
Let different constants :math:`\sigma_\pm` apply on the two legs. Then

.. math::

   \mathbf b=-\mu_0\sigma_\pm H(u)\widehat{\mathbf y},\qquad
   \Phi={\mu_0\operatorname{sign}(x)\sigma_\pm\over2}
                (\sqrt{1+4u}-1) \quad (u>0),

with :math:`\Phi=0` in the closed region. The field is solenoidal;
its current is the field-aligned separating sheet. The continuous
potential makes :math:`\mathbf E=-\nabla\Phi` ideal and curl free,
including distributionally at the separator. On the upper plane it
satisfies the existing impedance for :math:`v_A=1`. The upper normal
current contains the required line trace
:math:`\int j_z\,dx=\sigma_- - \sigma_+`, despite pointwise
:math:`B_{0z}=0` at grazing. Tests check that trace balance and the
production impedance on both backends. This is a **local static**
example, not proof of global balance or dynamic IGRF closure; it shows
why unequal half sheets do not automatically require new exterior physics.

The :download:`source-geometry report
<../validation/igrf_current_geometry_2026-10-13.json>` records signed
weak-current terms, two-legged topology refinement, source histories,
negative controls, and the unresolved full-model status. Across six
separator legs, halving transverse differences quarters flux,
weak-divergence and sheet-Ampere errors. The finest relative errors
are below 1e-7. Using local geographic longitude instead of the
transported longitude label produces a persistent error detected by
the independent Cartesian weak test. The excluded apex arc shrinks
as the square root of the apex-radius offset; the entire gap leg
does not shrink to zero.

``scripts/tools/check_igrf_current_field.py`` separately tests whether
the production SH/radial-cell Green functions recover two smooth,
nonuniform IGRF FAC modes. Their alpha is shared across both legs and
has explicitly prescribed compact support in apex radius. It does not
replace independent cap amplitudes or singular sheets. The check
records the sampled net-current error before mean-free projection,
independent Cartesian curl/divergence errors, and both normal traces.
Expensive source projections are saved before running diagnostics and
can be replayed without retracing. Lower magnetic bandlimits restrict
the same coefficients, holding source quadrature fixed.

The first controlled reconstruction results are **not an acceptance
pass**. Errors below are relative Cartesian Ampere errors at six fixed
off-grid points, for the two current modes separately:

.. list-table::
   :header-rows: 1

   * - Magnetic degree
     - Source-grid degree
     - Radial cells
     - Ampere error, mode 1 / mode 2
   * - 4
     - 16
     - 4
     - 51.14% / 49.22%
   * - 12
     - 16
     - 4
     - 19.32% / 15.23%
   * - 12
     - 16
     - 8
     - 19.89% / 16.44%
   * - 12
     - 24
     - 8
     - 15.16% / 12.42%
   * - 20
     - 24
     - 8
     - 5.46% / 4.47%

Radial refinement alone does not improve the coarse result. Refining
the source quadrature and magnetic bandlimit does, but neither control
has yet been shown sufficient. The maximum sampled net-current error
falls from 1.16% to 0.128%; it must be budgeted, not silently dismissed
because the reconstructed magnetic field omits the constant mode.
Magnetic divergence remains below 3e-12 in the current-normalized units,
and the normal boundary traces below 3e-17 relative to B. Halving the
independent Cartesian differentiation step does not remove the Ampere
discrepancy. These checks separate magnetic solenoidality from accurate
recovery of the intended force-free current.

Durable reports and the compact source coefficient maps are available
for :download:`coarse angular refinement
<../validation/igrf_nonuniform_current_coarse_2026-10-13.json>`
(:download:`sources <../validation/igrf_nonuniform_current_coarse_2026-10-13.npz>`),
:download:`radial refinement
<../validation/igrf_nonuniform_current_radial_2026-10-13.json>`
(:download:`sources <../validation/igrf_nonuniform_current_radial_2026-10-13.npz>`),
and :download:`finer source/angular refinement
<../validation/igrf_nonuniform_current_angular_2026-10-13.json>`
(:download:`sources <../validation/igrf_nonuniform_current_angular_2026-10-13.npz>`).
Each report includes signed curl and prescribed-current arrays,
source-file hashes and the source-projection checksum. The reports
were replayed from these saved projections; no expensive tracing is
needed to reproduce their off-grid checks.
The :download:`numerical source snapshot
<../validation/igrf_nonuniform_sources_2026-10-13.tar.gz>` includes both
packages and the diagnostics/tests. The environment is NumPy 2.4.3,
SciPy 1.17.1, JAX 0.9.2, ppigrf 2.1.0 and pytest 9.0.3. The IGRF
coefficients are recorded explicitly in the source-geometry report.

Neither this source construction nor an accurate current reconstruction
alone establishes an ideal electric field, the interface Faraday
conditions, or the correctness of a boundary-loaded evolving IGRF
solution. Those remain required before enabling that model.

Source-aware magnetic reconstruction
------------------------------------

The follow-up isolates three numerical approximations: source quadrature,
angular truncation and radial interpolation. It retains the same compact
nonuniform alpha input and both zero-normal magnetic boundary conditions.
It does not broaden the current profile or change the upper load.

The spherical source grid is replaced by integration in the traced labels.
Writing :math:`F=\mathbf B_0\cdot(X_u\times X_v)`, the sphere measure is

.. math::

   d\Omega={|F|\over r^2|B_{0r}|}\,du\,dv.

For an ordinary current the change
:math:`u=r+(u_{\max}-r)t^2` removes the integrable grazing singularity in
this measure. The SH coefficients are full-sphere inner products, **not**
a least-squares fit over the source support. The paired legs cancel the
net radial current algebraically, without subtracting a mean. The flux
identity underlying this construction is checked independently by the
earlier differentiated-chart audit and by an analytic dipole Jacobian.

For a separating sheet, :math:`\alpha=\sigma(v)\delta(u-R_M)`, the
:math:`u` integral is evaluated exactly at :math:`u=R_M`. There is no
sampled narrow peak, thickness parameter or smoothing. Both legs share
sigma in this experiment; independently loaded half sheets and their
boundary line-current traces remain outside its scope.

The continuous radial reconstruction lives in
``scripts/tools/check_igrf_current_reconstruction.py``. It uses the same
solid-harmonic Green branches as the radial-cell reconstruction, but
integrates interpolated current coefficients rather than treating the
horizontal current as cellwise constant. For the paired sheets,

.. math::

   j_{r,n}=\sqrt{R_M-r}\,f_n(r),\qquad
   j_{{\rm df},n}={g_n(r)\over\sqrt{R_M-r}}.

Only the regular factors are interpolated on Chebyshev roots. With
:math:`s=R_M-t^2`, the singular current measure becomes
:math:`j_{{\rm df},n}(s)\,ds=-2g_n(s)\,dt`. This is a change of
integration variable, not regularization or an extra physical assumption.
The current-carrying field and its potential images are integrated
together, retaining zero normal field on both bounding spheres.
The interpolation is a square linear solve, without SVD truncation.

For the unchanged smooth-volume sources, eight radial samples give:

.. list-table:: Relative off-grid Ampere errors (two current modes)
   :header-rows: 1

   * - Angular degree
     - Original six probes
     - Six additional probes
   * - 12
     - 14.82%, 11.56%
     - 11.26%, 11.84%
   * - 20
     - 4.76%, 3.50%
     - 1.88%, 1.92%
   * - 28
     - 1.43%, 1.22%
     - 0.540%, 0.616%
   * - 40
     - 0.567%, 0.444%
     - 0.131%, 0.144%

These are norms across each probe set, not maximum pointwise error bounds.
Each field is differentiated independently in Cartesian coordinates and
compared with currents traced independently from the probe positions.
All angular cases reuse one source projection. At degree 40, the adapted
source quadrature with the old four-cell radial representation still
gives 1.43% and 2.27% on the original probes. The continuous radial
representation removes most of that remaining error without a fine
radial-cell grid. Angular truncation still matters; the compact input
has finite smoothness at its support edge. No global accuracy threshold
is inferred from these twelve probes.

The :download:`degree-40 volume report
<../validation/igrf_continuous_volume_degree40_2026-10-13.json>` and
:download:`source checkpoint
<../validation/igrf_continuous_volume_2026-10-13.npz>` preserve the
signed equation terms and permit immediate angular replay. The
:download:`adapted-source radial-cell comparison
<../validation/igrf_adapted_current_cells_2026-10-13.json>` uses the
same input and angular quadrature.

At angular degree 24, independent sheet-current moments at four unsampled
radii give the following maximum continuity defects:

.. list-table::
   :header-rows: 1

   * - Radial samples
     - Relative defect in :math:`(r^2j_{r,n})'=n(n+1)rj_{{\rm cf},n}`
   * - 8
     - 8.57e-3
   * - 12
     - 2.40e-7
   * - 20
     - 2.84e-8

The right-hand side is independently integrated on the actual sheet;
it is not defined by differentiating the interpolated radial current.
The 12-sample current interpolation error is 6.92e-8. Increasing the
Green quadrature from 48 to 72 points changes the magnetic coefficient
arrays by less than 1e-14; boundary normal fields are below 8e-17 relative
to the sampled field. These are **retained-harmonic** checks. They do not
demonstrate convergence of the full sheet jump, its singular footprint,
or a boundary-loaded electric field.

``tests/test_igrf_current_projection.py`` also differentiates analytic
regular and square-root-current reconstructions in Cartesian coordinates.
It checks Ampere's law, magnetic divergence, both normal traces and a
particular Faraday electric field. The latter is explicitly not assumed
ideal: adding the field-line potential and imposing both endpoint laws
are separate requirements. Geometry and Green integration are CPU setup;
the resulting ordinary LinearMaps apply to states and rates on both
NumPy and JAX, without retracing.

The :download:`12-sample sheet report
<../validation/igrf_continuous_sheet_order12_2026-10-13.json>` and
:download:`20-sample refinement
<../validation/igrf_continuous_sheet_order20_2026-10-13.json>` refer to
their durable source checkpoints by path and checksum. Both source
generation versions and the final diagnostics are preserved in the
:download:`reconstruction source snapshot
<../validation/igrf_reconstruction_sources_2026-10-13.tar.gz>`.
The :download:`targeted test record
<../validation/igrf_reconstruction_tests_2026-10-13.xml>` covers 343
tests on NumPy/JAX; it is not the full repository suite.

Evolving nonuniform currents: independent electric reconstruction
-----------------------------------------------------------------

``scripts/tools/check_igrf_current_induction.py`` reuses the stored smooth
and paired-sheet current coefficients. It does not change them to fit
electric data. For each reconstructed magnetic-rate column,

.. math::

   \dot{\mathbf b}=b_rY\,\widehat{\mathbf r}
       +b_{\rm cf}\nabla_\Omega Y
       +b_{\rm df}\widehat{\mathbf r}\times\nabla_\Omega Y,

   \mathbf E^*=r b_{\rm df}Y\,\widehat{\mathbf r}
       +{r b_r\over n(n+1)}\widehat{\mathbf r}\times\nabla_\Omega Y,
       \qquad \nabla\times\mathbf E^*=-\dot{\mathbf b}.

These expressions use dimensionless radius and magnetic columns; physical
electric columns have scale :math:`B_*L` per amplitude rate. The radial
solenoidal identity is needed for the tangential part of Faraday's law.
Cartesian numerical differentiation tests this identity independently.
The potential correction follows from

.. math::

   d\Phi=\mathbf E^*\cdot d\mathbf x,\qquad
   \mathbf E=\mathbf E^*-\nabla\Phi.

Thus ideality and Faraday use the **same** magnetic reconstruction.
The scalar integral is evaluated on neighbouring IGRF lines; its
transverse derivative supplies endpoint E. A separate integral of the
magnetic rate supplies the existing ribbon operator. The latter is
compared with the former, rather than with its own output. A deliberately
30% wrong magnetic rate fails the test. Geometry is traced separately
from electric quadrature, so adaptive event searches cannot evaluate a
current reconstruction outside its defined shell.

The :download:`smooth-current report
<../validation/igrf_current_induction_volume_2026-10-13.json>` uses degree
40 and the :download:`paired-sheet report
<../validation/igrf_current_induction_sheet_2026-10-13.json>` uses degree
48. Both test two independently evolving rate columns on northern and
southern cap/conjugate paths. With transverse step 2.5e-4 radians and
72-point line quadrature, maximum relative mapping errors are 1.19e-6
and 1.36e-6 respectively. Halving the transverse step quarters the
resolved differentiation error. Changing line quadrature from 48 to 72
points changes the finest-step reported errors by less than 3e-11.
These results validate the prescribed-rate mapping at the tested paths;
they do not select a current history from boundary loads.

The sheet exposes an avoidable quadrature error. Its finite-SH magnetic
field has a square-root cusp at the upper sphere. Plain arclength
quadrature gives roughly 1e-5 relative mapping error on the northern cap
at order 24. Using normalized path fraction :math:`f=1-(1-t)^2` with its
exact Jacobian gives 3e-8 at the **same** order. This changes the
integration coordinate, not the field, load or sheet thickness. The
:download:`ungraded control
<../validation/igrf_current_induction_arclength_2026-10-13.json>` preserves
that comparison. Closed paths still require enough nodes to resolve
their angular field variation; this change is not a universal low-order
quadrature guarantee.

An additional :download:`separator check
<../validation/igrf_current_induction_separator_2026-10-13.json>` uses
Phi=0 at each closed-line apex and each cap's upper endpoint. These seed
surfaces meet at the actual grazing curve. It compares Phi and the
tangential covector :math:`\mathbf E\cdot X_v` on both sides of the
separator, at two radii and longitudes on both legs. The other sheet
tangent follows B0 and has zero electric covector by ideality. Normal E need not be
continuous. Halving the apex-radius offset from 0.02 to 0.0025 reference
radii approximately halves each potential/tangential-E difference.
The 48/72-node results agree while the sides remain genuinely distinct.
This checks compatible electric seeding for the **finite-SH prescribed
fields**, not the infinite-degree magnetic jump or loaded half sheets.
The seeds are a diagnostic construction, **not an additional boundary
condition to impose on the loaded model**. Analytic dipole integrals
independently test both seed choices and both leg orientations.

Sheet angular convergence: values versus energy
-------------------------------------------------

The :download:`angular report
<../validation/igrf_sheet_observables_2026-10-13.json>` restricts a single
:download:`degree-48 source
<../validation/igrf_sheet_degree48_2026-10-13.npz>` to lower bandlimits.
The source has 28 regular-factor radial samples and 128 apex longitudes;
fresh 160-longitude moments at other radii give a maximum continuity
defect 7.8e-9. It measures Cartesian B averaged over spherical caps of
eight-degree angular radius centred on eight lower footprints and four
upper grazing points. These are explicit observables, not smoothing
inside the model.

.. list-table:: Differences relative to the finite degree-48 field
   :header-rows: 1

   * - Degree
     - Area-average differences, two modes
     - Missing magnetic energy, two modes
   * - 12
     - 2.92%, 3.56%
     - 7.50%, 10.18%
   * - 24
     - 0.277%, 0.233%
     - 2.54%, 3.43%
   * - 36
     - 0.198%, 0.143%
     - 0.847%, 1.157%

The full two-mode energy matrix retains cross terms and integrates both
solid-harmonic branches. Independent cap and radial quadrature refinements
change results by less than 1e-14 relative. An analytic toroidal field
tests the cap measure and volume energy separately from SH self-comparisons.
Since degrees are orthogonal in magnetic energy, the listed energy tail
is also the **squared** relative magnetic-field error in that norm,
against the finite reference. It must not be reported as the field error
itself. Degree 48 is not an exact infinite-degree reference.

The area averages meet a 1% inter-resolution comparison, but the energy
comparison still exceeds 1% for the second mode even at degree 36 versus
48. Therefore this experiment does **not** establish a 1% energy budget,
an angularly converged loaded evolution, or bounded pointwise sheet
fields. The long angular tail is distinct from the now-small radial and
line-quadrature errors. Full validation needs its effect on the loaded
trajectory, rather than only more accurate evaluation of prescribed modes.

The :download:`updated tests
<../validation/igrf_current_induction_final_tests_2026-10-13.xml>` and
:download:`source snapshot
<../validation/igrf_current_induction_sources_2026-10-13.tar.gz>` retain
the implementation and independent checks. The degree-48 source was
generated with the earlier reconstruction source snapshot linked above;
all four recorded generation-source hashes match that archive.

Boundary-loaded IGRF: same-trajectory acceptance audit
------------------------------------------------------------

``scripts/tools/check_igrf_loaded.py`` now assembles all of the following
in one finite magnetic state:

* Both normal magnetic traces, with the regular potential field below
  the ionosphere included in the energy.
* Nonuniform alpha on connected closed segments and independent alpha
  on each cap leg.
* Independent separating half-sheet amplitudes, including their radial
  current traces. One explicit zero-net-current constraint is applied;
  no current mean is silently subtracted from the magnetic source.

Caps use the whole inverse-apex interval :math:`f=R/u\in(0,1)`, not a
finite polar-cap cutoff. The continuation of the background used to name
these tubes is only a coordinate construction: exterior response energy
and exterior dynamics are not included. The current profiles use
Legendre polynomials in u on closed lines, in f on caps, and real Fourier
functions of apex longitude. Nonzero cap Fourier orders vanish at the
polar limit. The finite-SH magnetic reconstruction is still an
approximation to these currents, especially to delta sheets.

All geometry and load operators are prepared before evolution. Cap and
sheet lines are traced once for all radial samples. Known state/rate
amplitudes can be contracted before Green integration; an independent
test compares this exact linear rearrangement with applying the full
operator afterward. Neither optimization changes the equations.

The conductances and impedance are those of the earlier benchmark.
The upper incoming drive is now specified independently of the solution:
``-v cross B0`` for 100 m/s azimuthal motion, multiplied by
:math:`1+\tfrac12(1-e^{-t/(20\,s)})` after a steady start. It is an
incoming electric drive, **not** a prescribed total upper E or Br, and
not a native MAGE validation. An augmented matrix exponential evaluates
this known forcing exactly; its two auxiliary coordinates merely encode
the prescribed time function. The physical magnetic state is continuous.

The :download:`summary and controls
<../validation/igrf_loaded_2026-10-13.json>` and
:download:`complete numerical records
<../validation/igrf_loaded_evidence_2026-10-13.tar.gz>` retain the states,
rates, operators, source checkpoints and signed diagnostic values.
Every interface, boundary and work comparison uses the **same state
and rate**, at 0, 1, 5, 20 and 60 seconds. No new trajectory is substituted
for an inconvenient diagnostic.

.. list-table:: Loaded spatial refinement, not full-model acceptance
   :header-rows: 1

   * - Magnetic degree / normal degree / current degrees (P,M)
     - State coordinates
     - Combined endpoint mapping residual
   * - 12 / 12 / (2,2)
     - 390
     - 83.0%
   * - 24 / 12 / (2,2)
     - 390
     - 35.9%
   * - 24 / 16 / (4,4)
     - 728
     - 30.0%

The combined residual is the norm of all eight endpoint differences
divided by the norm of their directly loaded electric fields. Individual
probes do not improve monotonically. The largest endpoint discrepancy in
the last case is 0.0681 mV/m. Source-only refinement (20 to 28 radial
samples, 10 to 16 source quadrature nodes, 32 to 64 longitudes), at fixed
12 / 12 / (2,2), changes the initial energy by only 0.0131% and the combined
mapping residual from 83.00% to 82.97%. Thus insufficient source-integration
accuracy does not explain the much larger remaining discrepancy. The
two restricted cases use the same fine source checkpoint to separate
current-space size from magnetic representation.

For the 728-coordinate trajectory:

* Independent boundary/radial/time reintegration gives a relative
  integrated-energy discrepancy of 1.15e-6. The 32- versus 48-node
  radial energy matrices differ by 4.55e-16 relative. This establishes
  accuracy of the **finite model's work accounting**, not its complete
  local induction equations or an infinite-resolution energy norm.
* Independent retained normal-Faraday moments have residuals 2.56e-4
  and 3.14e-4 at the lower and upper spheres. Pointwise derivative
  residuals remain much larger. Retained moments alone are not a
  complete boundary check.
* The interface audit seeds closed lines at one ionospheric footpoint
  and cap lines at the **upper load**, then integrates the full solved
  magnetic rate. It does not impose a common potential on both sides.
  At decreasing apex-radius offsets 0.005, 0.0025, 0.00125 and 0.000625,
  the combined tangential-E mismatch is 13.2%, 6.16%, 11.2% and 14.4%.
  The apparent minimum at 0.0025 is not a converged interface value.
  Increasing line order from 24 to 36 and halving the transverse step
  leaves the shared-offset results essentially unchanged.
* Refining two endpoint probes from 48 to 72 line nodes and halving
  the transverse step changes their residuals by less than 1e-8 absolute.
  Their discrepancies therefore are not explained by line quadrature.

The current comparison must use the right notion of convergence. A
truncated SH delta sheet can have oscillatory pointwise curls even away
from the sheet. Such curls are useful for checking the represented
current, but are **not a legitimate standalone acceptance norm for a
distributional source**. The audit therefore also compares B circulation
around finite patches with the actual transported current through each
patch. Patches crossing the separator include the exact sigma-F line
integral. Their reference is not the projected current used to build B.
In the fine trajectory the combined finite-patch residuals are 30.7% for
the state and 22.1% for its rate. These also fail acceptance; the failure
is not merely an inappropriate pointwise delta-function comparison.
Refining contour/source quadrature from 16 to 24 nodes changes the
circulations by 2.03e-8 and the directly integrated currents by 3.07e-13
relative. The observed residuals are not quadrature uncertainty.

Why energy agreement does not settle this
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The continuum zero-volume-work argument uses **both** ideality and
field-aligned test currents. Here the reconstructed finite field has
current :math:`\mathbf j_N`, not exactly the specified distribution
:math:`\mathbf j=\alpha\mathbf B_0+\mathbf j_{sheet}`. The omitted
volume work is paired with :math:`\mathbf j_N-\mathbf j`; its weak limit
and electric reconstruction still need to be controlled. Positive H
and passive loads do not make that difference vanish. The present
H-only assembly is explicitly an experimental Galerkin candidate,
not an exact discrete implementation of every continuum equation.

The magnetic Green reconstruction follows its projected current closely
(the fine state/rate probe discrepancies are about 2e-8 in the stated
normalization). Source quadrature and radial interpolation are therefore
not the dominant problem exposed here. Increasing the smooth global
magnetic space alone does not give uniform improvement. A better
sheet-aware/conforming representation, or a derived and validated
nonaligned-volume contribution, must be assessed before treating this
as a production model. These results do **not** prove that the continuum
inductive mapping or the prescribed passive boundary is inconsistent.
They do rule out declaring this implementation fully validated.

``tests/test_igrf_loaded.py`` independently checks analytic dipole source
moments, both normal traces, lower-ball energy, ideality and load
passivity, exact versus adaptive evolution, current-space restriction,
and a rotating-dipole electric reconstruction. A deliberately changed
upper load must fail the interface check. Analytic smooth and delta-sheet
currents independently test the finite Ampere loops. The final source
snapshot and test record are included with the numerical evidence.

What remains for general IGRF
--------------------------------

1. Converge the nonuniform magnetic reconstruction, including source
   quadrature and radial interpolation. Source transport and flux
   conservation do not by themselves certify Ampere's law for the
   reconstructed magnetic field.
2. Converge the separating-sheet energy and independently loaded half
   sheets, including boundary line-current traces. The paired-sheet
   area averages and finite-SH electric-seed checks above do not replace
   these requirements.
3. Make the assembled non-manufactured IGRF candidate pass its independent
   boundary, finite-volume and interface checks. The same-trajectory
   experiment above is now implemented, but its failures are substantial;
   passing energy accounting alone cannot close this item.
4. Validate native input/reference compatibility and the researcher-facing
   workflow before enabling an ordinary curved ``Simulation``.

This is not merely a list of unrun tests on an otherwise completed general
solver. The independent cap/sheet amplitudes and both evolving normal
boundary fields are now assembled into one loaded diagnostic solve,
but that finite representation has not passed physical acceptance.
In particular, an exact ideal potential for a prescribed rate does not
prove that both prescribed endpoint laws admit that rate. A finite SH
projection also loses exact pointwise current alignment; its volume-work
defect must be measured or retained, not silently set to zero using the
continuum force-free assumption.

The separate mapping benchmark still tests a **nonzero current rate**;
see :ref:`igrf-inductive-mapping`. Its prescribed local fields do not
supply the missing global current-evolution closure. Neither these tests
nor the dipole pilot establish the slow-evolution physical regime for a
particular real event.

Representation controls after the loaded audit
--------------------------------------------------------------

The following are controlled alternatives, not accepted replacements for
the failed candidate. They keep the background, conductances, full upper
impedance, drive and independent half sheets unchanged.

**Integrable cap currents.** Near a simple radial apex,
:math:`u-r` is quadratic in distance along the field, and
:math:`B_{0r}` vanishes linearly. At the upper sphere, put
:math:`t=\sqrt{1-R/u}`. A finite normal current can therefore require
:math:`\alpha\sim 1/t`, rather than a bounded alpha. The ``grazing`` cap
space uses polynomials in t divided by t, retaining the polar Fourier
factor. Since :math:`du=2Rt/(1-t^2)^2\,dt`, its tube-integrated current is
finite. The leading singular coefficient is a solved quantity; no
nonzero current is prescribed at grazing. This permits the regularity
already allowed in the dipole current space, without replacing a delta
sheet by a layer of finite width.

Independent dipole tests integrate the resulting finite normal current
and compare finite-patch Ampere circulation with an analytic, continuous
toroidal magnetic field. The patch integral itself must use a
square-root coordinate at the separator; ordinary fixed-order Gaussian
quadrature in u does not resolve the new integrable source. A zero
reference current is reported with an absolute residual and a null
relative residual, not with an artificial normalization floor.

**Natural magnetic traces.** The ``free`` current-field option retains
the radial Green field's normal traces and adds independent potential
fields. The earlier ``zero-normal`` option adds potential images to each
current column first. With a complete common harmonic space these are
exactly equivalent coordinates. Tests compare the fields, lower
continuation, energy Gram matrices, boundary loads and time histories
under the explicit invertible coordinate transformation. With a smaller
independent potential space, retaining the natural current traces allows
boundary structure tied to the currents to survive outside that space.
In this representation the potential coordinates are not the total Br;
the energy below the sheet and every Faraday check use the **total**
normal field, including the current contribution.

Neither change makes the global SH current projection exactly aligned
with B0. Their mathematical motivation and passing component tests must
not be mistaken for convergence of the loaded solution. Increasing the
earlier normal degree from 16 to 24 at fixed magnetic degree 24 did not
help: the combined endpoint residual changed from 29.99% to 31.63%, and
the finite-patch state-current residual from 30.69% to 31.08%. The
bounded-versus-grazing comparison at degree 16 also did not resolve the
failure. In particular, these controls do not establish that a single
missing singular factor was the cause.

The diagnostic now applies the matrix exponential to the state rather
than forming the full exponential. Boundary work is assembled in
bounded-memory batches, and its independent check integrates power from
the actual evolving fields. Source checkpoints retain traced positions,
background fields and area measures, allowing higher harmonic degrees
to reuse geometry. These are numerical-cost reductions, not changes to
the equations or substitutes for source-quadrature convergence.

**The cap logarithm needs its own quadrature treatment.** For the
integrable grazing cap, horizontal current moments contain
:math:`\log(R-r)`. Multiplication by :math:`t=\sqrt{R-r}` makes them
bounded, not analytic. In particular, increasing radial interpolation
order while keeping the same ordinary cap quadrature can sample an
increasingly underresolved logarithm.

The current-moment audit now subtracts the actual endpoint coefficient
times

.. math::

   k(u;r)={R/u\over\sqrt{(u-R)(u-r)}},\qquad
   \int_R^\infty k(u;r)\,du
     =2\sqrt{R/r}\,\operatorname{asinh}\sqrt{r/(R-r)}.

It adds this integral back analytically. The decaying subtraction kernel
changes neither the specified current nor its strength; it is an exact
add/subtract identity. No radius offset, current cutoff, smoothing width,
or fitted regularization parameter is introduced. An independent dipole
benchmark includes the polar Fourier factor and has an elementary closed
form. At fixed 28 source nodes its error stays below 3e-8 down to
:math:`R-r=10^{-8}`, where ordinary quadrature has more than 20% error.
The remaining radial interpolation and general IGRF source quadrature
still require their own controls. This component fix is **not** evidence
that the loaded model has converged.

**Check the full boundary trace, not only the retained equations.** The
independent normal-Faraday integration now reports all moments up to the
magnetic degree, with a separate retained-potential-space residual. It
also reports the physical L2 norm, accounting for the normalization of
the real spherical harmonics. The added test constructs a solve whose
retained equations pass while the omitted boundary modes fail. In the
loaded degree-48 control, the retained residual was about 1e-4 while the
full represented residual exceeded unity. Therefore small retained weak
residuals and excellent energy agreement cannot certify the boundary law.
Similarly, the machine-precision initial ``A x + f = 0`` residual checks
only the finite system's equilibrium. A steady physical solution also
requires the independently evaluated curl of E to vanish. Starting from
the former does not establish the latter; the audit retains t=0 alongside
the evolving samples rather than excluding that discrepancy.

**Cost changes.** Geometry checkpoints also support refinement of the
current-amplitude space, independently of magnetic degree. Explicit
``--reproject`` recomputes the moments with the current quadrature code;
without it, a compatible checkpoint preserves its stored moments. The
report identifies the current-moment rule. Apex roots and seed derivatives
are evaluated in batches, using the same bracket and coordinate tolerance.
An independent scalar-Brent comparison agrees to 4.4e-16 relative in the
128-apex timing control; batched root evaluation is 17 times faster there.
This is not a claimed speedup for the complete simulation. The audit/test
extra now declares SciPy >= 1.15 for its batched bracketed root finder;
the production runtime requirement is unchanged.

Exponential evaluation also uses the invertible physical energy
coordinates :math:`H=LL^T`, :math:`z=L^Tx`, so that
:math:`U=z^Tz/2`. Cholesky and triangular solves change coordinates,
not the equations or their rank. In the degree-48 timing control the
generator's one-norm changes from 3344 to 15.6; the five-time history
takes about two seconds. The old and normalized evaluations agree to
1.5e-12 in states and 1.9e-11 in rates in the tested loaded histories.
No SVD cutoff, artificial damping, or removed mode is involved.

None of these changes supplies a missing exterior plasma model or changes
the upper load. The unresolved representation requirement is to recover
the transported volume and sheet currents, solenoidality, and boundary
traces together. Applying a local magnetic-jump correction alone would
not meet it. Likewise, replacing a continuous current by singular wires
would need special care: an ideal line current has logarithmically
divergent magnetic self-energy. Its pointwise Biot--Savart field cannot
simply be inserted into this finite-energy evolution and integrated on a
grid that happens to miss the wires.

The :download:`representation-control summary
<../validation/igrf_representation_2026-10-13.json>` and
:download:`compact evidence/source archive
<../validation/igrf_representation_evidence_2026-10-13.tar.gz>` retain the
same-trajectory checks, states, rates, commands and source provenance.
Large regenerable system matrices and geometry checkpoints are not
duplicated in this archive. The historical source snapshots preserve the
ordinary-quadrature controls; the final snapshot includes subtraction.

.. list-table:: Representation controls (relative residuals)
   :header-rows: 1
   :widths: 40 20 20 20

   * - Magnetic / potential / current degrees
     - Endpoint E
     - Finite-patch current, state / rate
     - Integrated energy
   * - 32 / 16 / (3,3), ordinary source rule
     - 31.74%
     - 10.85% / 11.07%
     - 5.49e-7
   * - 48 / 16 / (3,3), ordinary source rule
     - 39.01%
     - 16.88% / 17.31%
     - 1.15e-7
   * - 32 / 32 / (3,3), ordinary source rule
     - 30.26%
     - 10.76% / 11.07%
     - 5.33e-7
   * - 32 / 16 / (5,5), ordinary source rule
     - 13.09%
     - 19.37% / 11.94%
     - 5.86e-7
   * - 48 / 24 / (7,7), ordinary source rule
     - 33.46%
     - 22.96% / 19.65%
     - 9.37e-8
   * - 32 / 16 / (5,5), logarithm subtracted
     - 21.69%
     - 19.89% / 13.53%
     - 5.92e-7
   * - 48 / 24 / (7,7), logarithm subtracted
     - 48.94%
     - 27.43% / 40.09%
     - 8.60e-8
   * - 32 / 16 / (5,5), subtracted, finer source quadrature
     - 17.50%
     - 19.73% / 12.96%
     - 5.92e-7
   * - 48 / 24 / (7,7), subtracted, finer source quadrature
     - 43.21%
     - 25.97% / 32.80%
     - 7.98e-8

These are separate re-solves with the same background, drive and loads,
not alternate evaluations of one selected history. Each row checks all
equations on its own history. The changes are not uniformly improving;
the subtracted results make clear that improving a source integral does
not guarantee improvement of this finite-space loaded solve. Nor does
the smaller energy residual justify choosing the higher resolution.
General curved evolution remains disabled. The final targeted component
suite passes 373 tests across NumPy and JAX; that is a regression result,
not a replacement for the failed physical acceptance checks.

The joint source control changes 24/28/96 radial/source/longitude nodes
to 40/32/128, keeping the magnetic and current trial spaces fixed.
It is an uncertainty control, not an extra magnetic resolution level,
and two such quadratures do not constitute a rigorous error bound.
At degree 48 this control changes the sampled endpoint fields by 5.32%,
the actual integrated current rate by 11.43%, and the total magnetic
energy by 1.33%. These changes must not be confused with the much smaller
**energy-balance residual within either discretization**. The source
uncertainty is not closed, and simultaneous boundary, current, interface
and energy convergence has not been demonstrated. There are no remaining
runs pending in this recorded comparison.

.. _igrf-sheet-green:

Source-space sheet inverse: a component result
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``check_igrf_radial_current.py`` implements a different representation,
not another increase in global harmonic degree. Radial Ampere determines
the toroidal magnetic field through a scalar surface Poisson equation.
In the dimensionless audit units, write

.. math::

   \mathbf b_T=\widehat{\mathbf r}\times\nabla_\Omega T,
   \qquad \Delta_\Omega T=rj_r,

   G(\mathbf n,\mathbf n')=
      {\log(1-\mathbf n\cdot\mathbf n')-\log 2+1\over4\pi},
   \qquad T={1\over r}\int G\,dI,\qquad dI=r^2j_r\,d\Omega.

The kernel has zero mean and satisfies
:math:`\Delta_\Omega G=\delta-1/(4\pi)`.
An individual half-sheet contribution therefore carries an explicit
uniform counterterm. The full physical volume-plus-sheet source must
still satisfy the original zero-net-current constraint: only then do
all counterterms cancel. This is a source decomposition, **not permission
to subtract an unbalanced physical current mean**.

The traced sheet/sphere intersections are represented by continuous
great-circle panels. Each panel retains its integrated current; its
magnetic Green integral is evaluated analytically. The field therefore
retains a magnetic jump at every geometry resolution. There are no
point wires, softened kernels, epsilon displacements, finite sheet
thicknesses or truncated angular expansions in this component.
Polygonal geometry and piecewise-constant line density remain explicit
numerical approximations, and both are refined.

Energy is evaluated with a second, independently derived expression:

.. math::

   r^2\int |\mathbf b_T|^2d\Omega
      =-\iint G(\mathbf n,\mathbf n')\,dI\,dI'.

Its self-panel logarithm is integrated analytically after subtraction;
adjacent-panel corner singularities use a Duffy change of variables.
This gives finite sheet energy without hiding divergent wire energy
between sample points. Independent analytic ring solutions check the
field, one-sided jump, current circulation and energy. A nonuniform
ring is also checked against the log-sine Fourier identity. These
CPU geometric-integration tests do not imply a new JAX production path.

The IGRF experiment retains the saved states and analytic rates of the
degree-32/potential-16/current-(5,5) finer-source history. It extracts
the two independent half-sheet amplitudes without refitting them.
At :math:`r=1.16` reference radii, four fixed spherical caps cross the
actual separating curves. Observation integrals are split where each
curve intersects a cap boundary; enclosed current is integrated
separately. Geometry is prepared once per resolution and reused for
all times and rates.

.. list-table:: Successive refinement of this sheet component
   :header-rows: 1
   :widths: 25 25 25 25

   * - Panels per half sheet
     - Enclosed current change
     - Enclosed current-rate change
     - Shell energy-density change
   * - 32 to 64
     - 1.12%
     - 0.323%
     - 0.486%
   * - 64 to 128
     - 0.565%
     - 0.154%
     - 0.126%
   * - 128 to 256
     - 0.0640%
     - 0.0178%
     - 0.0320%

These are norms over the same saved times, not comparisons between
different solutions. At 256 panels the independently evaluated
circulation residual, including the explicit Green counterterm, is
1.1e-11 for states and 4.1e-12 for rates. Observation-quadrature changes
are below 3.7e-9 relative; source-energy quadrature changes are below
1e-14. Those small residuals certify integration of the **panel source**,
not the much larger geometry/density refinement error. They must not be
compared directly with the earlier full-current residuals.

Here "shell energy density" means the toroidal sheet contribution per
radial interval on this one interior sphere. It is **not** integrated
gap energy, lower-ball energy, boundary work, or an energy-balance test.
The report also retains its analytic rate :math:`x^TH\dot x`.
Volume/sheet cross terms must be retained when assembling total energy.

There is a concrete reason not to insert this component alone into the
loaded solver. For a sheet :math:`\sigma\mathbf B_0\delta(u-R_M)`,
the full and toroidal jumps at a transverse sphere intersection are

.. math::

   [\mathbf b]=-\sigma\,\mathbf n_S\times\mathbf B_0/|\nabla u|,
   \qquad
   [\mathbf b_T]=\sigma B_{0r}
      {\widehat{\mathbf r}\times\nabla u\over|\nabla_Su|^2}.

They coincide in the axisymmetric dipole case but not in general IGRF
geometry. In twelve sampled points on four IGRF legs, the missing
poloidal jump is approximately 0.1--8.8% of the full required jump.
Resolving radial Ampere alone is therefore not sufficient to claim
field-aligned sheet current. The following subsection addresses the full
sheet field independently. Volume sources, compatible traces and all
energy cross terms still need incorporation, followed by a new loaded
evolution and the complete same-trajectory boundary/interface/current/
energy checks. None is replaced by this component's identities.

The :download:`component report
<../validation/igrf_sheet_green_2026-10-13.json>` retains the actual
panel geometry, fluxes, time-dependent amplitudes and rates, signed
equation terms, current-coordinate provenance and source hashes. Its
``full_model_accepted`` is false. A :download:`source and test snapshot
<../validation/igrf_sheet_green_sources_2026-10-13.tar.gz>` preserves the
implementation and the 388-test targeted NumPy/JAX regression result.
The retained arrays allow the numerical
checks to be replayed without temporary geometry checkpoints, for example::

   import json
   import numpy as np
   from scripts.tools.check_igrf_radial_current import cap_circulation

   report = json.load(open("docs/validation/igrf_sheet_green_2026-10-13.json"))
   level = report["levels"][-1]
   check = cap_circulation(
       np.array(level["vertices"]), np.array(level["radial_current_flux"]),
       report["radius_reference_radii"], np.array(report["cap_centers"][0]),
       report["cap_angular_radius_radians"], order=80,
   )
   circulation = np.array(report["sheet_amplitudes"]) @ check["circulation"]

.. _igrf-continuous-sheet:

Continuous full-sheet reconstruction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``check_igrf_sheet_field.py`` now evaluates the **whole magnetic field**
of the two separating half sheets, including their poloidal field. It
integrates the continuous Biot--Savart source, rather than projecting
the sheet onto spherical harmonics. Write

.. math::

   \mathbf b_S(\mathbf x)={1\over4\pi}
     \sum_{\ell=\pm}\int I_\ell(v)
       \int_{\Gamma_\ell^G(v)}
       {d\mathbf X\times(\mathbf x-\mathbf X)
        \over|\mathbf x-\mathbf X|^3}\,dv,
   \qquad I_\ell=d_\ell |F(v)|\sigma_\ell(v).

Here :math:`d_\ell=(-1,+1)` are the two traced directions. The oriented
curve runs inward from the upper sphere to the ionosphere. Its
mathematical continuation :math:`\Gamma^G` adds an inward radial ray
from infinity to the upper endpoint and a radial segment from the lower
endpoint to the origin. The radial kernels are integrated analytically.
They are necessary: truncating the current at its endpoints and using
Biot--Savart alone would reconstruct the solenoidal part of an
artificially nonconserved source, not the requested current.

**These returns are not a magnetospheric model or extra gap currents.**
They define a particular Green inverse. In the gap the magnetic field
is solenoidal and has the desired curl after the global net-current
constraint is imposed. An individual unbalanced column retains an
explicit radial compensation associated with the origin source; it
must cancel against the other sheet/volume columns. Both this term
and its cancellation are independently tested. The exterior return
energy is not physical and must not enter the gap energy. The lower
physical field is still the regular potential continuation of total
normal magnetic field, not the artificial radial-current extension.
The original upper impedance and prescribed drive are unchanged.

Geometry uses traced directions, Chebyshev interpolation in
:math:`\sqrt{R_M-r}` and periodic Fourier interpolation in apex longitude.
The known sphere radius is retained exactly, and direction normalization
is differentiated explicitly. Source curves remain continuous; numerical
quadrature points are not interpreted as physical wires. Alignment
with the independently evaluated IGRF is checked off the interpolation
nodes. Adaptive quadrature samples the continuous source and raises on
nonconvergence. Vectorized SciPy quadrature reduces Python overhead;
geometry and magnetic columns are reusable across all states and rates.
There are no new evolution coordinates.

The :download:`full-sheet component report
<../validation/igrf_sheet_field_2026-10-13.json>` uses the **same saved
half-sheet amplitudes and rates** as the previous subsection. It samples
four points on each physical bounding sphere and four interior sheet
patches. These are still not re-solved histories. Its refinements give:

.. list-table:: Full-sheet reconstruction controls
   :header-rows: 1
   :widths: 30 25 25 20

   * - Radial geometry degree / longitude nodes
     - Maximum current-direction error
     - Boundary-field change, states
     - Boundary-field change, rates
   * - 12 / 24
     - 2.19e-4
     - --
     - --
   * - 16 / 32
     - 3.73e-5
     - 8.14e-5
     - 1.29e-4
   * - 20 / 48
     - 6.99e-7
     - 1.71e-5
     - 3.77e-5
   * - 24 / 64
     - 7.13e-9
     - 3.13e-7
     - 7.43e-7

These are dimensionless relative errors/changes, not percentages, and
the geometry degrees are **not a magnetic harmonic bandlimit**. Tightening
both quadrature tolerances tenfold changes the final boundary fields
by 4.4e-16 relative in this case. This tolerance comparison is distinct
from the geometry-refinement uncertainty.

The required full magnetic jump is recovered, including the poloidal
part that the toroidal-only inverse cannot supply. Raw two-sided probes
at offsets 0.01, 0.005 and 0.0025 reference radii approach the required
jump. Extrapolating the two larger offsets gives a relative state-jump
error 1.87e-4; repeating with the two smaller offsets gives 4.77e-5.
The corresponding current-rate jump error is 9.23e-6. The raw finest
state difference still has a 0.424% finite-offset error. Extrapolation
is a **diagnostic of the limiting jump**, not a correction applied to
the computed magnetic field.

Independent checks also recover the analytic dipole sheet field to
roundoff and recover zero off-sheet curl and divergence for a balanced
IGRF sheet by Cartesian differentiation. An unbalanced half sheet
instead gives the analytically required radial compensation; a test
that silently assumed it had zero curl would be incorrect.
An independent geometric Jacobian also checks the source magnitude,
:math:`\mathbf K_S=\mathbf B_0/|\nabla u|` for unit sigma, not merely
its direction. Both sampled legs agree to better than 5e-8 relative.
The new reconstruction tests are CPU tests. General portable induction
operators continue to be tested separately on NumPy and JAX.

The :download:`geometry checkpoint
<../validation/igrf_sheet_field_2026-10-13.npz>` retains all four static
interpolants, and the report retains amplitudes, rates, signed field
and jump terms, quadrature controls and provenance. The
:download:`source and test snapshot
<../validation/igrf_sheet_field_sources_2026-10-13.tar.gz>` preserves the
implementation and the final **395 passing targeted tests**. Ruff and
the strict Sphinx build also pass. For example the
finest boundary fields can be replayed independently of temporary files::

   import json
   import numpy as np
   from scripts.tools.check_igrf_sheet_field import continuous_sheet_field

   report = json.load(open("docs/validation/igrf_sheet_field_2026-10-13.json"))
   with np.load("docs/validation/igrf_sheet_field_2026-10-13.npz") as saved:
       geometry = {key: saved["d24_v64_" + key]
                   for key in ("coefficients", "derivatives", "orders", "flux")}
   amplitudes = np.array(report["sheet_amplitudes"])
   field, error = continuous_sheet_field(
       geometry, np.array(report["boundary_points_reference_radii"]),
       longitude_degree=(amplitudes.shape[1] // 2 - 1) // 2,
       rtol=2e-8, atol=1e-10,
   )
   history = field @ amplitudes.T

**Remaining acceptance work.** This establishes a convergent candidate
for the complete separating-sheet magnetic contribution. Boundary-field
convergence is not a boundary-Faraday residual, and the toroidal energy
test above is not total energy of this new full-sheet field. The volume
FAC contribution needs the corresponding current-conserving inverse
for all independent cap sources. The following subsection adds a smooth
volume reference with exact near-field kernel cancellation, but does not
complete the grazing-cap source quadrature. The
composite reconstruction must then supply both load traces, all magnetic
energy terms and cross terms, and a newly solved history on which the
full boundary, current, interface and energy tests pass together.
General curved ``Simulation`` remains disabled.

.. _igrf-volume-green:

Unprojected volume FACs and complete energy cross terms
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``scripts/tools/check_igrf_volume_field.py`` adds a continuous volume-current
reference, independent of the magnetic SH projection. For an observation
:math:`\mathbf x`, write source points as
:math:`\mathbf y=\mathbf x+s\boldsymbol\omega`. The volume Jacobian
cancels the integrable Biot--Savart singularity exactly:

.. math::

   \mathbf b_V(\mathbf x)
   = {1\over4\pi}\int_{S^2}d\Omega_\omega
       \int_{\{s\ge0:\;a<|\mathbf x+s\boldsymbol\omega|<R\}}
           \boldsymbol\omega\times
           \mathbf j(\mathbf x+s\boldsymbol\omega)\,ds.

This uses the audit's dimensionless units, :math:`\mu_0=1`. The inner
sphere's tangent cone is an explicit integration boundary, with a square
root substitution for its ray intersections. The lower ball is excluded,
not treated as a current-filled part of the gap. No self-cell is omitted,
and no denominator is softened. Tests recover analytic spatially varying
dipole FAC fields and the independent IGRF field
:math:`\sum_n\mathbf x\times\mathbf B_n/n`, including at both bounding
spheres. Independent Cartesian differentiation checks Ampere and zero
magnetic divergence.

The volume field alone is **not** the complete Green inverse. Radial
continuations of the actual endpoint current make the source continuous
through the two spheres. As with the sheet inverse, these are mathematical
returns, not exterior dynamics. Their field **inside the gap** is part of
the reconstructed field and its complete energy, including cross terms.
Only energy in the fictitious exterior/interior continuations is excluded;
the physical lower ball is instead regular and potential. Global current
balance is not replaced by silent subtraction of a mean.

The endpoint integral has a separate source-resolution issue. On a compact
nonuniform dipole control, volume-quadrature changes were already much
smaller than the changes in endpoint returns. Increasing the whole
three-dimensional quadrature therefore wastes work. The implementation
now accepts reusable endpoint positions and **weighted radial fluxes**,
:math:`j_r\,dS`. The IGRF check prepares these in the existing traced
:math:`(u,v)` coordinates. The same source samples also supply current SH
inner products when those are needed; no separate current-profile
implementation is introduced. The source-aligned rule is not automatically
a singular quadrature for arbitrary observations on its own bounding
sphere: those boundary traces still require an independent convergence
check.

The inverse current tracer now advances batches, with a distinct apex for
each tube. Its ODE error norm is tightened by the square root of batch size;
changing batch size and integration tolerance is checked against independently
traced labels. Its short arclength windows only bracket apex events: they
do not discretize magnetic currents or alter field-line connectivity.

The :download:`volume reconstruction summary
<../validation/igrf_volume_2026-10-13.json>` records the two existing
nonuniform compact FAC modes at one interior point and six neighbouring
Cartesian probes. Unlike the earlier current-projection check, the
comparison is directly :math:`\nabla\times\mathbf b-\alpha\mathbf B_0`,
not the difference from an SH-projected current. Both columns are retained
separately in the :download:`raw source report
<../validation/igrf_volume_source-2026-10-13.json>`.

.. list-table:: Actual-current reconstruction, fixed endpoint rule
   :header-rows: 1
   :widths: 30 35 35

   * - Volume quadrature order
     - Current residual
     - Magnetic divergence
   * - 8
     - 0.9985%
     - 0.5580%
   * - 12
     - 0.4814%
     - 0.1774%
   * - 16
     - 0.03182%
     - 0.01889%

These norms combine the two source columns and use their actual-current
norm as denominator. Their separate final current residuals are 0.0250%
and 0.1452%; the aggregate must not be read as a uniform error for all
possible currents. Azimuthal quadrature uses twice the listed order.
No magnetic harmonic cutoff changes between rows.

The :download:`halved derivative-step control
<../validation/igrf_volume_step-2026-10-13.json>` changes the combined
current residual to 0.03094% and divergence to 0.01879%. The change in the
curl itself is 0.00130% of the actual-current norm. Separately refining
the endpoint source rule from order 24 to 32 changes its curl contribution
by 0.00223% of that norm. These are independent refinement differences,
not rigorous error bounds. A :download:`higher-order field control
<../validation/igrf_volume_field24-2026-10-13.json>` at the central point
changes the magnetic field by 0.01612% from volume order 16 to 24; it does
not supply additional curl or boundary probes.

The :download:`source, provider-data and test snapshot
<../validation/igrf_volume_sources_2026-10-13.tar.gz>` includes the actual
IGRF14 coefficient file, source hashes and the final **410 passing targeted
tests**. The numerical source study can be reproduced with::

   PYTHONPATH=.:src:../kompe/src python scripts/tools/check_igrf_volume_field.py \
       --output /tmp/igrf-volume-source.json
   PYTHONPATH=.:src:../kompe/src python scripts/tools/check_igrf_volume_field.py \
       --orders 16 --curl-step 0.001 --output /tmp/igrf-volume-step.json

**Full energy.** The new ``physical_energy_matrix`` computes

.. math::

   H^{\rm gap}_{ij}&=\int_{a<r<R}\mathbf b_i\cdot\mathbf b_j\,dV,\\
   H^{\rm below}_{ij}&=a^3\sum_{n,m}
       {4\pi\over n(2n+1)}\,
       (b_{r,i})_{nm}(a)(b_{r,j})_{nm}(a),\\
   U&={1\over2}x^T(H^{\rm gap}+H^{\rm below})x,\qquad
   \dot U=x^T(H^{\rm gap}+H^{\rm below})\dot x.

The lower coefficients are Schmidt semi-normalized and have no monopole.
Multiplying :math:`H` by :math:`B_*^2L^3/\mu_0` gives SI joules. Crucially,
both expressions use the **complete** magnetic columns and total inner
normal field, not separately added self energies. Volume--volume,
volume--sheet, potential--current and lower-continuation cross terms are
retained. Tests include nonzero cross terms and an independent volume
integral of the lower regular harmonics. Adding fictitious return-current
energy would violate this contract.

**Same-trajectory regression, not general IGRF acceptance.** A separate,
manufactured dipole problem combines two varying volume-FAC modes, a paired
separating sheet, a uniform potential field and a decaying dipole potential.
Its independently constructed ideal electric field satisfies volume
Faraday and gives the boundary work matrix. The test verifies that this
matrix equals minus the independently integrated complete energy metric.
Specifically, in dipole coordinates :math:`\psi=\sin^2\theta/r` and
:math:`\mu=\cos\theta`,

.. math::

   \mathbf b_F&=F(\psi)\nabla\varphi,\qquad
   F(\psi)\in\operatorname{span}
       \left\{\psi,{\psi^2\over2},
          {\mathbf 1_{\psi>1/R}\over R^2}\right\},\\
   \Omega&={\mu_{\rm ref}-\mu\over\psi^2}\dot F,\qquad
   \mathbf E_F=-\Omega\nabla\psi,\qquad
   \varpi^2\mathbf B_0\cdot\nabla\mu=-\psi^2.

Here :math:`\mu_{\rm ref}=0` on closed lines and equals the signed upper
endpoint :math:`\operatorname{sign}(\mu)\sqrt{1-R\psi}` on a cap. This
choice has a bounded polar limit and matches continuously at the separator.
The two potential columns use their analytic vector potentials,
:math:`\mathbf E=-\dot{\mathbf A}`. Thus the reference electric field is
not obtained by inverting the tested energy matrix or taking a time
difference of the reconstructed magnetic trajectory.

It then re-solves the passive loaded ODE with prescribed forcing from that
electric field, starting at a steady state. Boundary electric fields,
volume currents, sheet-current jumps and energy work use the **same solved
states and rates**, with quadrature refinement. The forcing is manufactured;
this is not the general IGRF cap/half-sheet solve or a MAGE history.

**Remaining limitation.** Smooth compact nonuniform volume FACs are a
reconstruction control. Their declared support :math:`u<2.2` and shared
alpha on both legs are not substitutions for the independent polar-cap
currents of the loaded model. The latter include grazing singularities;
the current ray rule does not claim to resolve them without additional
source-conforming integration. The full IGRF volume and sheet maps,
boundary traces, and complete energy must be assembled together before
re-solving and repeating boundary, current, interface and energy checks
on that same general trajectory. The passing dipole energy regression
does not close this remaining work.

.. _igrf-endpoint-green:

Source-conforming endpoint currents and particular-inverse freedom
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``scripts/tools/check_igrf_boundary_field.py`` treats the endpoint part
of the volume/sheet Green construction. The radial extensions are
**mathematical currents outside the gap, not conducting field lines**.
No electric potential is transported along them, and no conductivity,
ideality constraint or additional load is assigned to them. Their field
inside the gap enters the full magnetic energy; fictitious outside energy
does not. Physical field-line endpoints remain the actual IGRF intersections
with the two bounding spheres.

The endpoint source integral has two independent resolution requirements:
the transported current profile and the magnetic kernel at an observation
on the sphere. Raising an unrelated global magnetic harmonic cutoff does
not directly resolve either of them. The new quadrature uses the same
closed/cap source profiles as the loaded experiment. With :math:`v` the
geographic longitude **at the apex**, introduce

.. math::

   u_{\rm closed}=a+(R-a)\sin^2\lambda,\qquad
   u_{\rm cap}=R\sec^2\lambda,\qquad 0\le\lambda\le\pi/2.

For a grazing cap source,
:math:`\alpha=P(2\sin\lambda-1)\,f_m(v)\cos^m\lambda/\sin\lambda`.
Its conserved current flux has the finite measure

.. math::

   |F|\alpha\,du\,dv
   ={2|F|u^2\over R}\cos\lambda\,
     P(2\sin\lambda-1)f_m(v)\cos^m\lambda\,d\lambda\,dv.

The cancellation is analytic, including at :math:`\lambda=0`; no bound
is imposed on alpha. The entire polar cap is retained. Both legs have
separate signed flux columns; global balance is still a constraint on
the complete physical source, not subtraction of each column's mean.
The normalized endpoint directions and :math:`|F|u^2` are interpolated
once in these coordinates. Off-node comparisons with independent IGRF
tracing measure that geometry error separately from magnetic quadrature.

At a sphere observation, the source rectangle is split at its tube
labels. Two Duffy triangles per subrectangle map its local coordinates
as :math:`(s,st)` and :math:`(st,s)`. The Jacobian :math:`s` resolves
the integrable :math:`1/\text{distance}` magnetic kernel without a
softened denominator, omitted cell or displaced observation. Periodic
longitude is centred on the observation, avoiding a second unsplit copy
of its singularity. This is not a prescription for assigning a finite
point value to a physically singular lower separator footprint.

Independent tests recover the dipole endpoint geometry, signed source
flux, and exact magnetic continuation at both spheres. A separate
solid-harmonic solution for upper radial current
:math:`j_r=2\operatorname{sign}(\cos\theta)/R^3` checks the uncapped
grazing source without using the traced-source integral as its reference.
The common endpoint kernel is now shared by the sheet and volume audits.
A rotated boundary point whose norm differs by floating-point roundoff
is recognized at the sphere; genuinely outside points still fail. This
does not introduce a finite physical boundary offset.

The :download:`recorded IGRF endpoint study
<../validation/igrf_boundary_field_2026-10-13.json>` uses four independently
traced observations exactly on the two spheres, including an upper point
close to grazing and both a closed and a cap footpoint below. For the
constant-alpha control, the complete reconstructed magnetic field is
compared with the independent exact solution
:math:`\sum_n\mathbf x\times\mathbf B_n/n`. Both volume and endpoint
contributions are included in this comparison.

.. list-table:: Fixed endpoint geometry, independently refined quadrature
   :header-rows: 1
   :widths: 35 65

   * - Duffy quadrature order
     - Largest relative magnetic error across the four probes
   * - 8
     - 1.39e-4
   * - 16
     - 1.22e-5
   * - 32
     - 8.86e-8
   * - 48
     - 4.16e-8

This geometry uses degree 28 in the tube angle and 56 apex longitudes,
not a magnetic harmonic cutoff. Separately refining geometry from
degree/count 12/24 through 20/40 to 28/56 reduces the largest independently
tested endpoint-position error from 4.29e-4 to 2.64e-7 reference radii.
The largest final signed-flux relative error is 3.98e-7. Refining the
constant-alpha volume quadrature from 24 to 32 changes the result by
at most 2.2e-13 of the reference field norm; it is not limiting this test.

The same study retains independent cap legs with radial degree 1 and
longitude degree 1 in the grazing profile. The largest relative change
of an individual source column, measured over all four probes, decreases
from 1.03% for quadrature 16 to 32, to 0.00881% for 32 to 48. These are
refinement differences, not rigorous error bounds. In particular, this
grazing-source result concerns its **endpoint contribution**, not its
as-yet-unresolved complete volume magnetic field.

The :download:`independent finer upper-endpoint control
<../validation/igrf_boundary_control_2026-10-13.json>` reduces the largest
column change to 0.0000978% for quadrature 48 to 64. At order 64, changing
geometry from 28/56 to 36/72 changes these fields by at most 7.2e-11
relative per column. This separates the near-grazing kernel resolution
from the geometric approximation. No magnetic state-space resolution or
source profile changes in these comparisons.

The :download:`source, provider and test snapshot
<../validation/igrf_boundary_sources_2026-10-13.tar.gz>` preserves the
raw reports and finer-control driver, together with the **426 passing
targeted tests**, source hashes and provider coefficient file. Portable
operators were exercised with NumPy and JAX; the independent reconstruction
quadrature itself remains an explicit CPU reference.

Reproduce the principal study with::

   PYTHONPATH=.:src:../kompe/src python scripts/tools/check_igrf_boundary_field.py \
       --output /tmp/igrf-boundary-field.json

**Freedom in the particular inverse.** If two balanced reconstructions
have the same volume and distributional sheet currents and are solenoidal,
their difference in the spherical shell is a harmonic potential field.
Independent potential coordinates can compensate for this difference
when it is represented in their space. The composite, manufactured
dipole benchmark now explicitly adds a uniform potential field to one
volume-current column and a decaying potential field to its sheet column.
It reassembles the full gap/lower-ball energy and both boundary laws, then
re-solves the history. Physical states, current amplitudes, boundary fields
and energy agree with the unchanged independently prescribed solution.
Dropping current--potential cross terms would violate this test.

This is a test of **represented** harmonic freedom, not proof that every
continuation choice is resolved by a finite general IGRF potential basis.
The next complete solve still needs singular volume FAC maps sharing the
endpoint geometry, the full volume/sheet/potential energy, and independent
boundary, interface, current and work checks on that newly solved history.
The model's full-acceptance status therefore remains unchanged.

.. _igrf-tube-green:

Singular volume currents and full-energy controls
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``check_igrf_tube_field.py`` reconstructs continuous FAC volumes on the
actual two-leg field-line chart. Both spherical endpoint maps are
extracted from the **same** interpolated curves. The radial coordinate
only labels points on those traced curves; no radial conducting field
lines, electric boundary conditions or exterior dynamical states are
introduced. With :math:`\tau` increasing toward the ionosphere,

.. math::

   \mathbf j\,dV
   =\epsilon_\ell |F|\alpha\,{du\over d\lambda}
       \partial_\tau\mathbf X\,d\lambda\,dv\,d\tau,
   \qquad \epsilon_\ell\in\{-1,+1\}.

Closed legs share one amplitude; cap legs remain independent. The
grazing factor :math:`1/\sin\lambda` cancels analytically against the
source measure, not by bounding the current. Global current balance is
still an explicit restriction on physical combinations of the columns.

A three-dimensional Duffy rule integrates the Biot--Savart kernel.
Tensor-product contractions reuse the geometry without changing the
integral: in one dipole order-32 control they reduce evaluation time
from about 94 s to 0.52 s while retaining the same result to roundoff.
This is a timing observation, not a general performance guarantee.

The independent singular dipole reference uses

.. math::

   \psi={\varpi^2\over r^3},\quad
   \mathbf b=F(\psi)\nabla\varphi,\quad
   \nabla\times\mathbf b=F'(\psi)\mathbf B_0.

For :math:`t=\sqrt{1-R\psi}` on caps, the two current profiles
:math:`(1,2t-1)/t` integrate to
:math:`F=(2/R)(1-t,t-t^2)`. Their constant continuation onto closed tubes
has **zero current, not zero magnetic field**. Tests cover both spheres,
the volume, independent magnetic differentiation, shared separator
geometry and the identical tensor-product evaluation.

Fixed quadrature is not uniformly adequate. At an actual-IGRF upper
probe with :math:`\lambda=0.03`, its constant-current errors at orders
12, 24 and 48 are approximately :math:`4.67\,10^{-4}`,
:math:`2.52\,10^{-4}` and :math:`6.40\,10^{-4}`. The source chart is nearly
degenerate there, producing a narrow near-singular feature. This failure
is reproduced in the analytic dipole control; local adaptive quadrature
reduces that dipole field error to :math:`8.96\,10^{-8}` without changing
the current, source support or observation point. That run took about
100 s. Tighter adaptive trials were stopped because of cost; they are not
completed convergence evidence. A globally increased magnetic harmonic
cutoff would not correct this integration issue.

For the actual-IGRF grazing probe, adaptive relative tolerances
:math:`10^{-2}` and :math:`10^{-3}` (absolute tolerances :math:`10^{-4}`
and :math:`10^{-5}`) were both completed, using endpoint order 64. The
four independent half-cap/radial-profile columns changed by at most
:math:`6.04\,10^{-5}` relative to the finer result. These runs took about
126 s and 343 s, with 458 and 1257 local subdivisions respectively.
The fixed order-48 rule still differs from the adaptive result by 27%
for one column. **Fixed-order convergence away from tangency is not an
adequate acceptance check for a full energy or boundary assembly.**
This comparison is not yet a uniform error bound or a cheaper accepted
quadrature strategy for all assembly points.

Away from tangency, independent differentiation of the reconstructed
IGRF field also recovers six nonuniform grazing current profiles. At
quadrature orders 16, 24 and 32 the relative Ampere errors are
:math:`4.21\,10^{-4}`, :math:`3.91\,10^{-5}` and :math:`1.20\,10^{-6}`;
the corresponding normalized divergence errors are :math:`1.77\,10^{-3}`,
:math:`1.25\,10^{-5}` and :math:`1.11\,10^{-6}`. These controls use balanced
paired caps and retain the actual geographic apex longitude. They are
local component checks, not validation of independently loaded halves.

The manufactured full-energy benchmark now evolves **seven** coordinates:
two smooth FAC modes, the separating sheet, two potential modes and the
two singular FAC modes above. It independently assembles boundary work,
the complete gap Gram matrix and the regular lower-ball energy, retaining
all cross terms, then re-solves from the steady initial state. Analytic
ideal electric fields supply the manufactured drive, independently of
the computed energy matrix. With quadrature orders 16, 32 and 64, the
relative energy/work matrix discrepancies are :math:`1.17\,10^{-8}`,
:math:`2.21\,10^{-10}` and :math:`3.71\,10^{-12}`. The corresponding
current-history errors are :math:`2.48\,10^{-9}`, :math:`4.69\,10^{-11}`
and :math:`7.92\,10^{-13}`. Boundary fields, currents, energy and rates
are checked on those same re-solved histories, also after changing the
represented harmonic part of the particular current inverse.
An additional reference integrates the dipole field-line inductance
analytically along each line. Its one-dimensional current-energy matrix
agrees with the independently sampled volume Gram matrix, including all
smooth-FAC/singular-FAC/sheet cross terms.

The singular volume current produces a continuous square-root magnetic
cusp. Consequently a finite-width probe across a sheet includes an
:math:`O(\sqrt h)` **volume-current** contribution. It must not all be
compared with the delta sheet alone. The trajectory test now independently
checks finite-area Ampere including the analytic integral of the singular
volume current and the sheet, as well as the separate zero-width limit.
No term is subtracted from the physical solution to obtain agreement.

These are reference/component results, not a newly accepted general
loaded IGRF trajectory. The remaining sequence is to finish the demanding
IGRF volume quadrature controls, assemble the combined source-space
volume/sheet/potential energy, then re-solve and independently check
boundary Faraday, interface currents, volume equations and work on that
**new** trajectory. The old trajectory is not validated by these changes.

The :download:`raw reconstruction report
<../validation/igrf_tube_field_2026-10-13.json>` retains fixed and adaptive
columns, timings and source hashes. The :download:`test/environment record
<../validation/igrf_tube_environment_2026-10-13.json>` records **445 passing
targeted tests** across the main 443-test run and the two added focused
checks. Portable tests use NumPy and JAX; the independent source integrals
are CPU references. The :download:`source/test overlay
<../validation/igrf_tube_sources_2026-10-13.tar.gz>` retains the changed
sources and JUnit properties, including the re-solved benchmark histories.
Apply it over the preceding endpoint-study snapshot identified by its
SHA-256 in the environment record. Reproduce the IGRF quadrature study with::

   PYTHONPATH=.:src:../kompe/src python scripts/tools/check_igrf_tube_field.py \
       --output /tmp/igrf-tube-field.json

Reproducing the earlier full-space controls
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To reproduce the subtracted source controls with the current code::

   PYTHONPATH=.:src:../kompe/src python scripts/tools/check_igrf_loaded.py \
       --degree 16 --normal-degree 12 --radial-degree 3 --longitude-degree 3 \
       --radial-order 40 --source-order 32 --longitudes 128 \
       --cap-profile grazing --current-field free --output /tmp/igrf-geometry.json
   PYTHONPATH=.:src:../kompe/src python scripts/tools/check_igrf_loaded.py \
       --checkpoint /tmp/igrf-geometry.npz --reproject \
       --degree 32 --normal-degree 16 --radial-degree 5 --longitude-degree 5 \
       --current-field free --output /tmp/igrf-subtracted32.json
   PYTHONPATH=.:src:../kompe/src python scripts/tools/check_igrf_loaded.py \
       --checkpoint /tmp/igrf-geometry.npz --reproject \
       --degree 48 --normal-degree 24 --radial-degree 7 --longitude-degree 7 \
       --current-field free --output /tmp/igrf-subtracted48.json

Reproduction
------------

From the repository, with the configured PynaMIT/Kompe environment::

   PYTHONPATH=.:src:../kompe/src python scripts/tools/check_igrf_evolution.py \
       --output /tmp/igrf-manufactured-evolution.json
   pytest -q tests/test_igrf_mapping.py tests/test_igrf_evolution.py \
       --backend numpy --backend jax --data-source fallback

   PYTHONPATH=.:src:../kompe/src python scripts/tools/check_igrf_currents.py \
       --output /tmp/igrf-current-geometry.json
   PYTHONPATH=.:src:../kompe/src python scripts/tools/check_igrf_current_field.py \
       --degrees 4 8 12 --sampling-degree 16 --cells 4 \
       --output /tmp/igrf-current-field.json
   pytest -q tests/test_igrf_currents.py \
       --backend numpy --backend jax --data-source fallback

   # Replay without tracing the volume source geometry again:
   PYTHONPATH=.:src:../kompe/src python scripts/tools/check_igrf_current_reconstruction.py \
       --replay docs/validation/igrf_continuous_volume_2026-10-13.npz \
       --degree 40 --output /tmp/igrf-continuous-volume.json
   # Generate paired-sheet sources and refine their radial representation:
   PYTHONPATH=.:src:../kompe/src python scripts/tools/check_igrf_current_reconstruction.py \
       --source sheet --degree 24 --radial-orders 8 12 20 \
       --longitudes 64 --output /tmp/igrf-continuous-sheet.json
   pytest -q tests/test_igrf_current_projection.py \
       --backend numpy --backend jax --data-source fallback

   # Evolving-current mapping; --separator adds the one-sided seed check:
   PYTHONPATH=.:src:../kompe/src python scripts/tools/check_igrf_current_induction.py \
       --checkpoint docs/validation/igrf_sheet_degree48_2026-10-13.npz \
       --orders 24 48 72 --separator --output /tmp/igrf-current-induction.json
   # Resolved fields and energy, using one fixed source projection:
   PYTHONPATH=.:src:../kompe/src python scripts/tools/check_igrf_current_reconstruction.py \
       --replay docs/validation/igrf_sheet_degree48_2026-10-13.npz \
       --degree 48 --longitudes 144 --angular-degrees 12 24 36 48 \
       --output /tmp/igrf-sheet-observables.json

   # Generate the complete loaded candidate and audit the same history:
   PYTHONPATH=.:src:../kompe/src python scripts/tools/check_igrf_loaded.py \
       --degree 24 --normal-degree 16 --radial-degree 4 --longitude-degree 4 \
       --radial-order 28 --source-order 16 --longitudes 64 \
       --output /tmp/igrf-loaded.json
   # Or replay a source checkpoint extracted from the evidence archive:
   PYTHONPATH=.:src:../kompe/src python scripts/tools/check_igrf_loaded.py \
       --checkpoint /tmp/igrf-loaded-fullcap24-2026-10-13.npz \
       --degree 24 --normal-degree 16 --output /tmp/igrf-loaded-replay.json
   # Independent source/current/normal-space restrictions are explicit:
   PYTHONPATH=.:src:../kompe/src python scripts/tools/check_igrf_loaded.py \
       --checkpoint /tmp/igrf-loaded-fullcap24-2026-10-13.npz \
       --degree 12 --normal-degree 12 --radial-degree 2 --longitude-degree 2 \
       --output /tmp/igrf-loaded-restricted.json
   pytest -q tests/test_igrf_loaded.py --backend numpy --data-source fallback

The diagnostic refuses to overwrite an existing report. Tests also verify
the independent IGRF provider, endpoint flux conservation, reversed paths,
vector-frame invariance and negative controls. Passing this bounded
benchmark must not be relabelled as full-model validation.


.. _igrf-energy-development-2026-10-19:

Energy development record, through 2026-10-19
---------------------------------------------

The following sections were moved verbatim from the current-status page.
Their references to "current", "new" and "final" are historical.
See :ref:`igrf-validation` for the active formulation, newer source
quadrature controls and remaining acceptance requirements.

Retained dynamic reference, not the latest steady state
-------------------------------------------------------

The retained reference is ``joint-native32-energy80-continuity.npz``, SHA256
``bfb50ae60d6f820d6c8969df609c1335c2a08d0d95182162b6a702a5b75d0afb``.
It uses corrected grazing source integrals and independently integrated
current-continuity derivatives. The corresponding toroidal energy change
is included **before** re-solving. No extra source integration points or
physical degrees of freedom are required for that radial refinement.

The four reports ``joint-energy80-continuity-currents.json``,
``joint-energy80-continuity-full-energy.json``,
``joint-energy80-continuity-boundaries.json`` and
``joint-energy80-continuity-weak.json`` all identify this exact history.

* At gap fractions 0.45 and 0.97, the CF Ampere derivative defects are
  at most 1.15e-9 and 1.50e-8. The complete reconstructed-current moment
  errors are 1.43e-5 and 1.64e-5; the unchanged DF interpolation now
  dominates. These combine the radial, differentiated CF and DF errors
  in their common harmonic norm, not the raw CF sample interpolant.
* An additional off-grid point about 30.6 m below the upper sphere
  gives a complete current-moment error of 1.18e-4. Source quadrature
  changes from order 64 to 96 are below 3.5e-14 at all tested radii.
  The still-closer 1.1 m probe is an original interpolation node; its
  tiny derivative error is not independent interpolation evidence.
* Independently integrating the total magnetic field, including all
  cross terms and the lower ball, agrees with the assembled energy
  within 7.2e-15 at cutoff 80. Radial energy orders 48 and 80 agree.
  Reintegrating boundary power on finer surface rules, with prepared
  source traces held fixed, closes the finite budget within 1.04e-14.
  **Neither result bounds the omitted harmonic tail.**
* Lower/upper weak Faraday errors in degrees 1--80 remain
  **1.914%/0.712%**. Their diagnostic quadrature changes, measured
  between orders 80 and 96, are 3.69e-12/8.92e-8 of the full rate norm.
  The lower degree-1--64 value is 0.612%; omitting the newly observed
  high band would conceal the larger full-band error.
* Worst sampled lower/upper normal Faraday errors remain
  **23.3%/1.24%**. Closed/cap ribbon mismatches remain **5.79%/1.74%**.
  These failures are essentially unchanged by the current repair.

The boundary matrix and drive are bit-for-bit unchanged. Steady closure
does not depend on magnetic energy: the earlier independent reintegration
of every retained lower-potential equation gives a 3.18e-9 relative dual
work residual. Yet unretained steady curl remains. On the new trajectory,
the lower weak defect is mainly dynamic, whereas the upper defect is
mainly steady. Neither source quadrature alone nor steady initialization
alone explains the remaining failures. No finite missing interface jump
or algebraic overdetermination has been established.

The lower free-potential coefficients also remain bit-for-bit unchanged.
The existing pure-potential tail counterexample therefore still applies:
at cutoff 80 one allowed direction has omitted energy between 14.84 and
87.09 times its retained energy. This is a **representation** limitation,
not a negative-energy instability. It is not a bound for the actual full
trajectory, whose potential and FAC fields have cross terms. Uniform
energy accuracy, strong boundary convergence and complete electric-field
reconstruction remain unproved; the current repair does not fix them.

The worst-case direction must not be confused with the actual history.
The existing ``-scalar-tail.json`` control estimates much smaller omitted
lower-potential energies along the saved states and rates: at quadrature
order 16 the largest upper estimates are 8.11e-8 and 1.26e-6 of their
respective retained energies. These concern only the free lower
potential, not the full field with FAC cross terms. A small quadratic
error along a rate also does not bound every tested mass-matrix action,
especially against poorly resolved trial directions. Thus the worst-case
counterexample invalidates a uniform accuracy claim, but does not by
itself prove that energy error causes the observed Faraday residual.

The source fixes, radial-energy identity and existing physical contracts
pass **206 targeted tests** (``grazing-energy-tests.xml``). Including the
new surface-energy identities, **211 targeted tests** pass in
``surface-energy-tests.xml``; these are not full-model acceptance tests.
The corrected
source-only intermediate history has suffix ``-panels``. Its coarse
``joint-energy80-panels-weak.json`` upper moments were underintegrated;
``-weak-fine.json`` retains the independent 80/96 control. Weak-check
defaults now scale with the tested harmonic degree, but are not error
guarantees. Historical controls and mathematical details follow.

Surface-integral potential energy: an independent representation
----------------------------------------------------------------

The new surface-energy controls use the current
``joint-native32-energy80-continuity.npz`` history, not a re-solve.
They test a way to integrate the actual scalar potential without
raising the volume-current harmonic cutoff. No correction has yet
been applied to the evolution matrix.

For a scalar jump :math:`\chi` on :math:`S_a`, let
:math:`K=n\times\nabla_S\chi`, in the audit's :math:`\mu_0=1` units.
The regular-inside, decaying-outside magnetic field has squared norm

.. math::

   H_\infty(\chi_i,\chi_j)
    =\frac1{4\pi}\iint_{S_a\times S_a}
       \frac{K_i(x)\cdot K_j(y)}{|x-y|}\,dS_x\,dS_y.

This is the surface-curl/single-layer representation of the Laplace
hypersingular form; the boundary-integral framework is described in
the `ETH BETL documentation
<https://www.sam.math.ethz.ch/betl/doc/html/xhtml/ch01s04.html>`_.
It is not a new constitutive law. On a sphere it also has the positive
scalar-difference representation, with :math:`d=|n-m|`,

.. math::

   H_\infty(\chi_i,\chi_j)
    =\frac{a}{8\pi}\iint_{S^2\times S^2}
       [\chi_i(n)-\chi_i(m)][\chi_j(n)-\chi_j(m)]
       \left(\frac1{d^3}+\frac1{4d}\right)\,d\Omega_n\,d\Omega_m.

Both have harmonic multiplier :math:`a\ell(\ell+1)/(2\ell+1)`
when the norm is measured on the unit sphere. A constant gauge has
zero energy. Tests compare arbitrary harmonic mixtures and all their
cross terms against the independent solid-harmonic energy.

The gradient product rule subtracts the source density at the target
and restores its exact single-layer integral :math:`V1=a`. The scalar
product rule can instead subtract the squared tangent Taylor
difference. Its exact integrated contribution is
:math:`(a/5)\int_{S_a}\nabla_S\chi_i\cdot\nabla_S\chi_j\,dS`.
That coefficient is independently tested; it is not a penalty added
to the model. Neither rule moves a source or softens a singularity.

These identities do **not** make arbitrary product quadrature reliable.
On the difficult regional direction, ``--surface-energy gradient``
gives negative estimates. The unsubtracted positive scalar rule stays
positive but, at 128 longitudes, its omitted/retained estimate grows
from 78.83 to 105.99 when transverse order increases from 8 to 16; the
independent norm bounds are about 14.84--87.09. Both controls are
therefore rejected for assembly. Positivity alone is not enough.

Tangent subtraction improves this markedly, but resolution in both
surface directions matters. At equal total point count, order 16
with 128 longitudes estimates 9.918, below the lower norm bound,
whereas order 8 with 256 longitudes estimates 27.77. This identifies
an anisotropic near-diagonal integration error, not a negative physical
energy. The reports have suffixes ``-surface-tail``, ``-scalar-tail``,
``-taylor-tail`` and ``-taylor-longitude``. They remain diagnostic
controls, not evidence that a corrected trajectory has converged.

The separate ``joint-energy80-continuity-taylor-weak256.json`` repeats
orders 8 and 16 at 256 longitudes for this same trial direction. Its
omitted/retained estimates are **27.774 and 26.938**, a change of about
3%. Both lie within the independently estimated norm bounds, but those
bounds are broad. Longitude convergence, uniform trial-space accuracy
and the complete potential/current energy have not been established.
The orders here describe the **transverse surface-chart quadrature**,
not the volume radial discretization or the physical current paths.
Only diagnostic quadrature changes; no physical coordinates are added.

``potential_energy_quadrature.py`` now resolves the singular source
integral directly rather than testing another global product rule.
For every observation, it splits the source chart at that observation
and at the existing spline knots, then integrates Duffy triangles on
both legs of both regions. Physical areas come from the same traced
geometry. The scalar potential is evaluated directly, not interpolated
from a source table. The integrated positive bilinear density is

.. math::

   h_{ij}(x)=\frac{1}{8\pi a^3}\int_{S_a}
     [\chi_i(x)-\chi_i(y)][\chi_j(x)-\chi_j(y)]
     \left(d^{-3}+\frac{1}{4d}\right)\,dS_y,
   \qquad d=|x-y|/a.

Integrating this over observation area gives :math:`H_\infty`.
It is a nonlocal surface-integral density, not the local volume
energy :math:`|b|^2/2`. In these :math:`\mu_0=1` audit units,
the magnetic energy is :math:`x^T H_\infty x/2`.
For :math:`\chi_i=q_i\cdot n`, the independent harmonic eigenvalues
at degrees 1 and 2 give the exact local identity
:math:`h_{ij}=(\chi_i\chi_j/15+q_i\cdot q_j/5)/a`.
Tests check that identity with rotated observations, arbitrary mixtures,
constant gauges, different sphere radii, and the complete dipole chart.
The focused energy/source suite records 46 passing tests in
``source-conforming-energy-final-tests.xml``.
The preceding combined tube/boundary-source/work/potential/spectral suite
records 211 passing tests in ``common-work-final-tests.xml``, including
the target-normal and common-quadrature work regressions.

``joint-energy80-continuity-duffy-density.json`` applies the new rule
to the same unresolved lower-potential direction, without subtracting
its retained harmonics. At closed angle 1.3 and cap angle 0.15,
longitude 2.4 on both legs, source orders 12 to 16 change the density
by respectively 7.15e-5, 2.02e-5, 2.89e-5 and 1.73e-5 relative.
The repeated order-16/24 run in
``joint-energy80-continuity-duffy-density-verified.json`` further reduces
the changes from order 16 to 1.43e-6, 1.42e-6, 6.06e-6 and 7.95e-7.
``joint-energy80-continuity-density-products.json`` checks the **same
source integral at the same off-grid points** using the fixed product
grid. With 128 longitudes, increasing transverse order from 8 to 16
changes the first closed probe's error from +56.87% to +48.28%; this
is not convergence to the source-centred value. Even order 16 with
256 longitudes leaves errors from -7.27% to +2.63% across the four
probes. No source pair is coincident at these off-grid probes, so this
failure is not merely the omitted exact diagonal. The near-diagonal
kernel needs source-conforming integration. This directly separates
quadrature failure from a change in the selected potential or its
physical energy law.
The verified Duffy and fixed-grid reports record the identical
coefficient hash, so these are fixed-vector comparisons, not fresh
weak-direction selections mistaken for convergence.
These are local source quadrature changes, not global energy error
bounds. Observation integration, all matrix pairings, the upper
reflection and a matching dynamic re-solve remain required. None of
the rejected product-rule estimates is used to modify the model.

The diagnostic now also integrates over observations with
``--observation-grid``. It reuses exactly identical source panels at
each longitude within a batch, while reevaluating each observation's
singular panel. Scalar-only evaluations omit unused derivative bases
and Jacobians. These are computational changes, not approximations to
the source field. Mixed/reordered probes reproduce fresh evaluations
bit-for-bit; a complete manufactured dipole Gram test checks both
integrals and all cross terms. An unfinished observation sum is never
reported as a completed energy. The active coupled-work driver has
also lost its obsolete fixed-FAC solve branch: its complete replay
reproduces all saved matrices, coefficients and direct checks exactly.

The first completed whole-sphere controls retain exactly the same
diagnostic coefficient hash as the local checks. At source order 8,
the free-space Gram values (not physical energies in joules) are:

.. list-table:: Independent observation refinement, fixed potential
   :header-rows: 1

   * - Observation order per interval
     - Longitudes
     - :math:`H_\infty`
   * - 2
     - 32
     - 6.680265812e-6
   * - 4
     - 32
     - 6.522481714e-6
   * - 4
     - 64
     - 6.926673252e-6
   * - 8
     - 32 (phase 0)
     - 6.617124765e-6
   * - 8
     - 64 (phase 0)
     - 7.020712650e-6
   * - 8
     - 128
     - 7.020510674e-6

The first three are ``joint-energy80-duffy-global-o2-v32``, ``-o4-v32``
and ``-o4-v64``. Their transverse change is -2.36%; their longitude
change is +6.20%. The completed ``-o8-v128`` run retains all 16,384
observation samples. ``joint-energy80-observation-recombination.json``
then isolates longitude integration by exact subsampling: retain every
second/fourth longitude and multiply its weights by the stride.
No source action or potential changes in that comparison.

At observation order 8, the four 32-longitude phases range from
6.5600e-6 to 7.4806e-6. The two 64-longitude phases give 7.020712650e-6
and 7.020308698e-6, each within 0.0029% of the 128-longitude value.
Thus the earlier low-longitude total was aliased; the new total has
much stronger longitude evidence. The transverse change from order
4 to 8 at phase-0/64 longitudes is still about 1.36%.

Before the neighbouring-panel correction below, the independent
normal-field pairing is 7.060765265e-6, **0.573% above the positive
density integral**. Its net normal-flux defect is 9.68e-6 of area times
normal-field RMS. This is an integration discrepancy between equivalent
continuum formulas, not a model change.
The two-form comparison, source refinement and transverse refinement
are not interchangeable. **Complete global energy convergence has not
been demonstrated.** No one of these values is installed as model
energy or used to re-solve a trajectory; this is one diagnostic trial
direction, not a uniform matrix or actual-trajectory error bound.

Separate scalar/gradient norm controls at 128 and 256 longitudes
(``observation-norms-v128/256.json``) show why the old order-4
observation rule was insufficient. The scalar residual RMS increases
from 6.627e-5 at order 4 to 7.798e-5 at order 8, then changes by about
0.16% to 7.785e-5 at order 16. Longitude doubling barely changes the
last two norms. These are norm integrals, not convergence of the
singular double integral. The order-8 Taylor product control at 512
longitudes still changes its omitted/retained estimate from 27.774
at 256 longitudes to 31.474; it is not an accepted energy assembly.

A manufactured aliasing regression also distinguishes field sampling
from energy quadrature: a degree-32 cosine harmonic sampled on 64
longitudes gives twice its exact squared norm on the axisymmetric
chart. On 128 longitudes its norm is correct. The IGRF chart is not
bandlimited, so that example is a warning and regression, not a
universal sufficient quadrature rule.

There is now a less expensive operator route to the matrix pairings.
For the same scalar jump, the normal field is

.. math::

   b_r(x)=\frac{1}{4\pi a^3}\operatorname{PV}\int_{S_a}
      [\chi(y)-\chi(x)]\left(d^{-3}+\frac{1}{4d}\right)\,dS_y.

Subtract :math:`\nabla_S\chi(x)\cdot(y-x)` before integration. This
is a tangential degree-1 reference whose normal field vanishes at
:math:`x`, so no physical field is removed. The remainder is weakly
singular and uses the same source-conforming panels. The resulting
operator has multiplier :math:`-\ell(\ell+1)/(a(2\ell+1))`, verified
against independent solid harmonics, radius scaling, gauges and the
gradient-based Green formula. Forming
:math:`H_{ij}=-\int\chi_i b_{r,j}\,dS` after applying this operator
avoids a dense Gram product at every source integration point.
The batch evaluator uses this linear action by default; its optional
positive density is a separate energy-quadrature check.
The observation pairing uses a zero-mean scalar gauge and reports both
the resulting gauge correction and the independently integrated normal
flux. It does not project away a flux defect or impose zero mean on
the computed magnetic field.
The gauge is removed before summation, not by cancellation of two large
integrated terms. Completed observation reports retain hashed samples
of scalar, normal field and positive density. Longitude subsampling and
regional contributions can then be checked without repeating the
expensive source integrals. Source panels shared by opposite observation
legs are reused exactly, with no interpolation or rounded cache keys.

``joint-energy80-scalar-normal-probes.json`` tests the actual difficult
IGRF potential, not only harmonics. Source orders 16 to 24 change the
four normal fields by at most 1.59e-6 relative. This is local evidence,
not a uniform bound or an assembled energy matrix. The manufactured
whole-sphere test checks both normal-field pairings and positive
densities, including cross terms; both reach about 1.1e-6 relative
error at source order 16. ``scalar-energy-tests.xml`` records 185
passing source-solve, spectral-energy, interface-potential and work
tests. These do not constitute full-model acceptance.
