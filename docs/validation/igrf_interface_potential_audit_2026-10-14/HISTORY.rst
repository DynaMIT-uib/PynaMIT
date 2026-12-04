Interface-potential development record
======================================

Historical results, including rejected trials. See README.rst and
docs/source/igrf_validation.rst for the current formulation and status.
The failed lower-work driver is archived under rejected/lower_work.py;
its mixed-matrix output is no longer an accepted input to a solve.
The gradient-projected trial below was the result at that stage.
These experiments are a development record, not present acceptance.

Earlier result: gauge-safe projection and broad trajectory checks
-----------------------------------------------------------------

Two concrete numerical failures were found during local refinement:

* A potential's arbitrary constant gauge leaked into its magnetic
  harmonics through inexact scalar quadrature. The largest offending
  combination in the four-interval trial has physical gradient norm
  0.999994, but the stored SH64 coefficients imply 7112.25. Independent
  scalar and gradient projection on a finer rule give 0.8959802 and
  0.8959803. Even on the original rule, gradient projection gives
  0.896206, whereas scalar projection of the explicitly subtracted
  residual still gives 190.53. Omitting Y00 is not sufficient to remove
  a large gauge from an inexact numerical integral. That normalized
  basis combination has mean -2001.88 but mean-free RMS 0.008997:
  the arbitrary gauge is about 222,500 times its spatial variation.
* The eight-interval trial contains potential modes that its SH48 energy
  integration cannot distinguish. A positive eigenvalue near 1e-18
  passed the old positivity-only check; the resulting trajectory is
  numerically unusable and **rejected**, not a physical instability or
  validation result. The diagonally scaled full matrix has 40 modes
  below the standard dimension-times-roundoff numerical-rank threshold.
  Reassembling that eight-interval space with the corrected projection
  also fails at the same energy cutoff (minimum -1.39e-18); this time
  preparation stops before any time integration.

The lower projection now uses integration by parts for the independent
C1 scalar jumps:

.. math::

   c_{\ell m} =
   \frac{\int_{S_a}\nabla_S Y_{\ell m}\cdot\nabla_S\chi\,dS}
        {\ell(\ell+1)\|Y_{\ell m}\|_{S^2}^2}.

This is the same scalar expansion, independent of its arbitrary
constant, not a new constitutive law or a smoothing penalty. The
retained-harmonic component is subtracted using the **same quadrature's
Gram matrix**, rather than assuming sampled harmonics are exactly
orthogonal. Singular prescribed liftings and FAC are not replaced by
this C1 identity. In the corrected trial the largest truncated gradient
norm is 1.0000000004 at SH48 and 1.00478 at SH64, instead of 1.0568 and
7112.25. Remaining quadrature error is still reported, not clipped.

``energy_resolution`` now checks scaled numerical rank before evolving.
It neither discards modes nor shifts eigenvalues. Scaling each coordinate
by its diagonal energy makes the check independent of coordinate units.
A manufactured test distinguishes an unresolved positive-roundoff matrix
from a well-resolved diagonal matrix with widely different units.

``local-coupled-n4-gradient-s16-l48.npz`` is a complete new coupled solve,
with all potential/current energy cross terms and the original physical
loads. All following results refer to that exact trajectory:

* Independent direct normal-field evaluation gives lower Faraday errors
  **9.0716%, 4.1674%, 8.4127%** at cap, closed-0, closed-1. Refining the
  direct rule from 24 to 32 changes those normalized errors by less than
  2.8e-6. These are still failures, not convergence of the model.
* Broader harmonic moments give a **2.2861%** SH17--48 defect, versus
  8.60e-8 for the retained SH1--16 equations. The regional weak-row
  diagnostic still has about 0.29% integration disagreement. Retained
  equations agreeing does not establish the strong boundary equation.
* The independent endpoint/ribbon identity has steady mismatches of
  **0.6663% closed and 0.2545% cap**. Their dynamic maxima are about
  **0.9642% and 1.7123%**. Added-potential along-line orders 16 and 24
  agree closely. Prepared current-field ribbon order 8 is a separate,
  unrefined uncertainty; source Green integration is order 16 with 128
  segments. At the steady initial state, the magnetic flux rate vanishes,
  so that endpoint mismatch cannot be blamed on volume flux quadrature.
* Finite-area Ampere errors remain below 3.09e-6 for state and 2.64e-5
  for rate. These tests include transported volume FAC and separating
  sheets, with potential circulation zero analytically.
* The same history's lower-footprint and upper-grazing tangential
  electric differences decrease toward the interfaces. This finite-
  distance trend is not a distributional reconstruction proof.
* The finite energy budget closes, but this is not an independent
  continuum certificate. Cutoff 32 versus 48 changes the energy and its
  rate by about 0.4435% and 0.4522% on the fixed trajectory. The cutoff-32
  matrix is numerically rank deficient and is **not suitable for a solve**.
  Small integrated observables do not guarantee that every retained mode
  is resolved, and cutoff increments are not bounds on the omitted tail.

The unchanged boundary geometry is now evaluated by contracting its
shared along-line coordinate once. A 512-point IGRF check took 0.030 s
versus 0.883 s for the full volume contraction, with maximum difference
1.98e-14. Cache coordinates allow only floating-point roundoff; labels
still match exactly. No physical displacement or tolerance relaxation
of a Faraday/current/energy acceptance check was introduced.

The finite problem still has no independently prescribed normal magnetic
field and no demonstrated algebraic overdetermination. **This does not
prove existence of a continuum ideal electric reconstruction.** The new
checks show a real projection failure, fix it, and still expose a boundary
compatibility defect. Do not promote the current IGRF model to production
or infer that further potential refinement alone will settle it. The
energy representation and actual boundary fields must converge together;
upper-potential projection, current-space completeness and volume/interface
reconstruction remain part of that assessment.

Reproduce the corrected coupled trial (choose a fresh output name)::

   audit_dir=docs/validation/igrf_interface_potential_audit_2026-10-14
   OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
   PYTHONPATH=.:src:../kompe/src python "$audit_dir/lower_enrichment.py" \
     --history "$audit_dir/closure-lower16-p10-l48.npz" \
     --order 5 --radial-intervals 4 --logarithmic --shared-footprints \
     --replace-bounded-cap --pole-vanishing-lifting \
     --work-order 16 --work-longitudes 128 \
     --projection-order 16 --projection-longitudes 160 \
     --projection-degree 64 --output /private/tmp/igrf-gradient-repeat.json

The independent drivers are ``boundaries.py``, ``lower_normal.py``,
``lower_equation.py``, ``ribbon_check.py``, ``lower_energy_control.py``
and the lower/upper interface checks. Reports record history hashes;
cached NPZ preparations remain local audit data as explained below.
``broad-gradient-summary.json`` joins the new reports after checking
their trajectory hashes and explicitly excludes the failed finer trial.
All 408 targeted NumPy tests pass, including new manufactured gradient,
energy-rank and Jacobian checks; 93 portable physics tests pass on JAX.
Ruff checking/formatting and the strict Sphinx build also pass. These
identity/manufactured tests do not certify the unresolved IGRF trajectory.

Preceding lifting and direct-normal experiments
-----------------------------------------------

The preceding results include three coupled re-solves after a change to the
particular potential lifting, and a direct normal-field evaluation of
those same histories. This is the fixed IGRF13 benchmark, not a MAGE
trajectory or a production API change. The earlier local-curvature
experiments below remain conditional steady solves.

Earlier result: lifting, interpolation and independent normal field
-------------------------------------------------------------------

This round identifies three distinct numerical issues. None supplies a
reason to declare the boundary problem solved, and none requires a new
physical boundary law:

* The source-control driver previously selected a boundary row by probe
  and resolution without matching its history. A multi-history report
  could therefore combine the correct source error with another
  trajectory's normal rate and Faraday defect. Selection now includes
  the history path. This affected that combined diagnostic, not the
  original coupled solve or its independent boundary report.
* Interpolating the Cartesian components of a potential gradient does
  not preserve ``curl_S(grad_S chi)=0``. The direct source passes that
  identity, but its component interpolant fails badly near the northern
  pole. Differentiating one scalar interpolant fixes the identity inside
  each chart; it does not enforce shared scalar traces at chart joins.
  The scalar-only conditional solve does not improve every probe and is
  not promoted as a complete fix.
* The prescribed cap lifting carries unnecessary polar structure. Its
  resistance ratio uses the tangent to an apex-label circle, which
  rotates at the pole. Extending this ratio through the entire cap can
  leave a nonvanishing azimuthal m=2 density there, although the physical
  condition fixes only the grazing residue. The local planar identity
  ``Delta(rho^2 log(rho) cos(2 phi))=4 cos(2 phi)`` explains why such a
  density can burden a smooth free-potential space. This mechanism is
  supported by the controls, not a global regularity theorem.

``cap_residue_lifting`` replaces only the potential's particular profile
by ``r(v)*(1-t^2)/t``, where ``t=sin(chart angle)`` and ``r(v)`` is its
unchanged grazing residue. This is exactly representable in the existing
Legendre coordinates, with coefficients ``(2/3,-1/2,-1/6)``. It introduces
no transition width or source resolution. Its difference from the old
lifting lies in the old bounded, zero-residue potential span. **FAC
amplitudes, boundary laws and all raw energy/work pairings stay unchanged.**
Finite trial spaces need not be invariant under this choice, because
their independent lower potentials only approximate that bounded span.

At the northern cap ring of chart angle 1.5, the component-interpolated
lifting's spurious gradient curl falls from 3.59e-7 to 9.18e-11
B*/second. On the identical conditional scalar-gradient trial, the total
steady electric curl falls from 3.10e-8 to 9.31e-10 B*/second, about 33
times smaller. Other rings do not all improve. These are frozen-FAC
conditional tests, not evidence borrowed by the coupled trajectories.
See ``steady-pole-lifting-rings`` and ``lower-source-identity-and-traces``.
The source table has 24x64 samples but source-integration order **16**;
its filename is not a claim of order-24 Green integration.

``cap_lifting.py`` re-solves regional orders 2, 3 and 5 with that lifting.
All current/potential cross terms are retained. Their raw forms and
physical current space are unchanged; residue changes are below 3.33e-16.
The independent boundary, current and energy controls refer to the new
history hashes, never to an older trajectory.

The normal-field check now has an independent, untruncated evaluation.
For the lower scalar jump chi, its surface current is
``K = n cross grad_S chi``. At ``x=a*n`` the free-space normal field is

.. math::

   b_n(x)=-\frac{a}{4\pi}\int_{S_a}
      \frac{n\cdot\nabla_S\chi(y)}{|x-y|^3}\,dS_y.

Subtracting the l=1 potential ``a*grad_S(chi)(x).dot(n_y)`` leaves an
integrable kernel and adds zero normal field at x. ``lower_normal.py``
uses source-conforming Duffy quadrature on the actual chart regions;
it does not shift the observation, smooth the source, or fit Faraday's
law. The regular upper-trace cancellation remains harmonic and smooth.
Manufactured harmonics through degree 5 test signs, radius scaling and
batch axes. Harmonics through degree 3 also check the complete IGRF-chart
integration in every report.

.. list-table:: Lower Faraday errors with direct regional normal field
   :header-rows: 1

   * - Regional order
     - Cap
     - Closed 0
     - Closed 1
   * - 2
     - 7.137%
     - 2.997%
     - 8.049%
   * - 3
     - 6.387%
     - 2.637%
     - 9.013%
   * - 5
     - 9.638%
     - 1.797%
     - 4.521%

These are the time norms of total ``dot(b_n)+curl_S(E)`` divided by the
time norm of the normal rate, excluding its zero initial value. They
are point probes, not global error norms. For order 3, changing the
direct integration rule from 24 to 32 changes the normalized residual
by at most 4.4e-9; the manufactured-harmonic relative error is below
2.9e-13. The other two histories use order 24 after an order-16 control.
The diagnostic is converging, **but the coupled boundary error is not
converging uniformly**. It cannot be dismissed as harmonic evaluation
error. The order-3 evolving defect, after separately displaying the
steady contribution, remains 5.891%, 2.704%, 5.941%; this is not solely
an initialization error. No steady residual is subtracted for acceptance.

Finite-area current errors on all three histories remain below 3.09e-6
for state and 2.64e-5 for rate. Energy and symmetric work are positive;
algebraic energy defects stay below 1.1e-15. On the order-3 history,
energy cutoff 32 versus 48 changes energy by 0.4435% and its rate by
0.4522%. Those increments are not omitted-tail bounds. Lower footprint
and upper grazing electric differences decrease toward the interfaces
on that same order-3 history, but are not a distributional reconstruction
proof. Energy-cutoff and interface checks have not been repeated for
every new regional order; successful tests do not waive those gaps.
``pole-lifting-summary.json`` joins these reports after verifying their
trajectory hashes. All 177 targeted NumPy tests pass in
``lifting-and-normal-final-tests.xml``; Ruff checking/formatting and the
strict Sphinx build pass. No production or portable JAX path changed.

The finite ODE remains non-overdetermined, as established below. What
remains is a demonstrated defect in strong boundary compatibility of
its finite-space solution, together with the broader ideal-volume and
interface validation. Neither positive energy nor the improvements to
the particular lifting establishes continuum completeness. The next
coupled trial needs a locally resolved, constraint-consistent potential
space and its own energy integration, not a looser acceptance tolerance.

Reproduce the direct evaluation on a saved new history (fresh output)::

   audit_dir=docs/validation/igrf_interface_potential_audit_2026-10-14
   OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
   PYTHONPATH=.:src:../kompe/src python "$audit_dir/lower_normal.py" \
     --history "$audit_dir/pole-lifting-p3-l48.npz" \
     --boundaries "$audit_dir/pole-lifting-p3-boundaries.json" \
     --orders 24 32 --output /private/tmp/lower-normal-repeat.json

The JSON reports record source and trajectory hashes. The larger NPZ
checkpoints are local, ignored audit data; they are not embedded in the
documentation or promised to be available in a fresh checkout. Re-run
the preceding preparation drivers if those checkpoints are unavailable.

Constraint and local-curvature audit
------------------------------------

``closure-constraints-and-curvature.json`` checks the actual order-3
shared/logarithmic history, not merely a count of proposed equations.
Its 350 raw current coordinates have one global net-current constraint,
leaving 349 independent currents. There are 938 free lower and 588 free
upper potential coordinates. The embedding contains an identity block
for all 1875 independent states. Its complete energy and symmetric work
forms are positive; their minima are 1.07309e-7 and 4.51615e-8.

There is no independent clamp on either boundary normal magnetic field.
Lower scalar-jump variations have zero upper scalar trace; regular upper
potentials add no lower sheet current. Surface Faraday follows from the
corresponding weak evolution rows, rather than being appended as another
set of conditions on an already prescribed normal field. **The finite
ODE is not overdetermined. This does not prove continuum completeness or
an ideal electric reconstruction throughout the gap.**

One numerical restriction must not be mistaken for physics: the 250
lifting coordinates have only 100 independent singular-residue
conditions (two cap cusps and two sheet jumps). Fixing the other 150
bounded combinations selects a particular lifting. The independent C1
lower potentials must approximate that bounded freedom. Their adequacy
is a trial-space question, not 150 additional physical boundary laws.

The lower resistance has a genuine, unmodified equatorial degeneracy.
For ``K = n cross grad(chi)``, the symmetric principal-part eigenvalues
are proportional to etaP and etaP times ``(b0 dot n)^2``; Hall contributes
the antisymmetric part. Thus this is not a uniformly elliptic scalar
equation. A manufactured dipole solution with voltage cos(theta)^3
crosses the equator smoothly, including nonuniform conductance and Hall,
and is recovered without replacing zero normal field by an epsilon.
On 128 IGRF equatorial-chart samples, the derivative of ``b0 dot n``
along the tangential field is -2.5521 to -1.8232 per reference radius.
Halving the difference step changes it by at most 1.90e-9. The traced
curve itself has a maximum normal-field cosine 5.53e-5, so this is not
claimed to be an exact continuum equator or a general existence proof.

``steady_potential.py`` now tests local B-spline curvature with the FAC
and prescribed lifting fixed from that same history. Knot refinement
adds free potentials; it changes neither currents nor transmission laws.
Cap modes retain the required x^2 onset and the existing half-power and
logarithmic terms. Shared values/slopes remain unchanged. A common source
interpolant is checked against independent direct Green-field stencils;
the geometry-dependent ``n cross`` is applied at the target, not
interpolated together with the source gradient.

These are controlled tests of ``curl_S E = 0``. They do not validate the
dynamic magnetic rate, nor inherit the coupled histories' energy budgets.

.. list-table:: Signed steady curls at the three independent probes
   :header-rows: 1

   * - Radial intervals
     - Longitude degree
     - Lower coordinates
     - Cap
     - Closed 0
     - Closed 1
   * - 1
     - 12
     - 530
     - 4.140
     - -2.409
     - 2.190
   * - 2
     - 12
     - 630
     - 5.907
     - -1.109
     - 2.861
   * - 4
     - 12
     - 830
     - -0.4745
     - -1.645
     - 0.5452
   * - 8
     - 12
     - 1230
     - 0.5320
     - -1.456
     - 0.5063
   * - 4
     - 16
     - 1070
     - -0.2704
     - -0.7318
     - -0.5599
   * - 4
     - 24
     - 1550
     - 0.08320
     - -1.033
     - -0.3989

Entries are in 1e-9 B*/second, not percentages of state or dynamic rate.
All trials retain SH8, quintic local pieces, shared footprint/equator
traces, and the logarithmic curvature terms. Work uses 64 radial points;
longitude rules have 96 points for degree 12 and 128 for degrees 16/24.
Reports are ``local-curvature-q64``,
``local-curvature-source-control-q64``, and ``local-curvature-m16/m24-q64``.
**There is no uniform convergence demonstration here.** Increasing the
radial or longitude space alone does not remove every residual.

The cap's interpolated-minus-direct source contribution to curl is
2.45754e-10 B*/second, versus 1.13104e-12 and 7.91430e-13 at the closed
probes. In particular, the apparently excellent degree-24 cap value
partly cancels source-interpolation error: the residual with the same
interpolated source used in the solve is 3.28951e-10, not 8.31971e-11.
Both are reported, neither is subtracted from physical acceptance.

Increasing work to 96x128 at fixed four-interval/degree-12 space changes
the curls to -0.4332, -1.725, 0.5311 in the table's units. The local
pieces need their own integration control. ``--work-intervals`` splits
the physical mu coordinate at the same knots and retains the endpoint
change of integration variable. It is integration of the original
functions, not a new smoothing scale. With four intervals, degree 16,
and 16 Gauss points per interval, the curls are -0.3001, -0.7481, -0.5806.
Increasing to 24 points per interval gives -0.2888, -0.7579, -0.5780:
an absolute change of at most 1.13e-11 B*/second, much smaller than
the remaining closed-region defect. This does not certify the source
interpolant or a finer trial space. Reports and saved coefficients are
``local-curvature-m16-split16/split24``. The latter avoids constructing
the unused quadrature-size Q matrix and applies the physical load after
QR normalization; no mode is truncated or regularized.
The finite work remains positive and algebraic residuals are below
2.1e-14; neither fact substitutes for the failed strong check.

The final balanced trial uses eight intervals and longitude degree 16
(1598 lower coordinates), with 12 Gauss points per interval and 128
longitudes. Its signed curls are -0.2419, -0.4366, -0.07900 in the table's
units, compared with -0.2888, -0.7579, -0.5780 for the four-interval
degree-16 split-24 control. This is substantial improvement, especially
on closed leg 1, but not a uniform convergence study. At the cap the
interpolated-source curl is only 3.86848e-12 B*/second: its direct-source
error is now dominated by the measured source interpolation. The two
closed interpolated-source curls remain -4.35492e-10 and -7.82130e-11.
The final work minimum is 0.00193619 and the algebraic relative residual
is 3.20e-14. See ``local-curvature-n8-m16-split12`` and its saved
coefficients. Its finer trial needs its own integration/representation
control; it is not promoted to the coupled dynamics or declared accepted.
The raw gradient-coordinate condition number also grows to 7.68e8.
Invertible QR normalization keeps the physical work solve usable without
discarding modes, but the experimental coordinate set should not be
mistaken for a well-conditioned final representation before normalization.

Verification: 174 targeted NumPy tests pass in
``local-curvature-final-tests.xml``. The new cases cover analytic local
gradients, nested refinement, physical footprint limits, arbitrary-probe
source interpolation, the equatorial resistance degeneracy, an exact
Hall/dipole steady solution, and knot-split physical quadrature. Ruff
and the strict Sphinx build also pass. No production/JAX path changed.

Reproduce the conditional solve (use a fresh output path)::

   audit_dir=docs/validation/igrf_interface_potential_audit_2026-10-14
   OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
   PYTHONPATH=.:src:../kompe/src python "$audit_dir/steady_potential.py" \
     --history "$audit_dir/lower-complete-traces-p3-s16-l48.npz" \
     --domain lower --degrees 8 --lower-interface-order 5 \
     --lower-intervals 4 --longitude-degree 16 \
     --shared-footprints --logarithmic --refine-work \
     --order 24 --work-intervals 4 --longitudes 128 \
     --lower-maps "$audit_dir/lower-direct-q24.npz" \
     --output /private/tmp/local-curvature-repeat.json

Current result: lower equation versus representation
-----------------------------------------------------

The lower error is **not fixed**. The new checks support a finite-space
representation limitation; they do not identify a missing lower-boundary
equation or establish full-model validity. No physical law, load, current
mode, acceptance tolerance or singularity location was changed.

A lower potential variation with scalar jump chi and zero upper scalar
trace has the following exact gap-plus-ball energy and boundary work:

.. math::

   H(\chi,\dot b)=-\int_a\chi\,\dot b_r\,dS,\qquad
   D(\chi,b)=\int_a(n\times\nabla_S\chi)\cdot E\,dS
            =-\int_a\chi\,\operatorname{curl}_S E\,dS.

Thus the weak induction equation implies the lower surface Faraday
equation when tested against arbitrary admissible chi. A finite space
only enforces its corresponding moments. This is not a theorem
reconstructing the full ideal electric field throughout the gap.

``lower_equation.py`` independently integrates curl moments by parts
using the constitutive E and computes the magnetic rate from its physical
harmonic reconstruction. It copies neither H nor D rows. On the original
order-3 replacement history, the retained SH1--16 residual is 1.03e-10
of the normal-rate time norm on the solve rule, and 6.70e-8 on a 64x160
check rule. The omitted SH17--48 residual is 4.94590%. Increasing the
check rule from 48x128 to 64x160 changes it from 4.94594% to 4.94590%.
The 40-point diagnostic overestimated the high band; it was not converged
for that diagnostic. See ``lower-equation-p3-q40/q48/q64``. Independent
differences of probe positions agree with the curl Jacobian to about
2.4e-12 relative, ruling out that particular stencil mismatch.

The old regional bubbles vanish in value and slope at the footprints.
Only native global harmonics carried their common values and slopes.
``--shared-footprints`` adds those common traces using the same apex
radius u on both sides:

.. math::

   u=a+(R-a)\sin^2\gamma\quad\hbox{(closed)},\qquad
   u=R/\cos^2\gamma\quad\hbox{(cap)}.

The scalar value and physical u derivative match, including derivatives
of the polar Fourier factors. The functions vanish at the closed equator
and preserve the prescribed FAC/sheet lifting. Manufactured charts and
independent differences test these identities. On the fitted IGRF chart,
the shared-gradient mismatch is about 1.90e-5 relative at apex-radius
offsets 1e-6; it grows to 2.20e-4 at offsets 1e-8 as the square-root chart
becomes ill-conditioned. There is no claim of exact numerical matching
arbitrarily close to the curve.

``lower-common-footprints`` tests these modes alone;
``lower-complete-traces`` combines them with the previously derived
x^2 log|x| curvature terms. Here ``complete`` names selected trace
features, **not a complete or accepted model**.

.. list-table:: Coupled solves with unchanged lower SH16 and currents
   :header-rows: 1

   * - Space
     - Lower cap
     - Lower closed 0
     - Lower closed 1
     - SH17--48 residual
   * - Shared, order 2
     - 3.732%
     - 8.565%
     - 2.147%
     - 4.484%
   * - Shared, order 3
     - 5.371%
     - 6.782%
     - 11.856%
     - 4.251%
   * - Shared + logarithmic, order 2
     - 5.558%
     - 7.370%
     - 4.717%
     - Not evaluated
   * - Shared + logarithmic, order 3
     - 4.099%
     - 4.909%
     - 9.551%
     - 3.984%
   * - Shared + logarithmic, order 5
     - 10.066%
     - 2.738%
     - 4.412%
     - 3.426%

Point checks use direct current fields and potential continuation 64;
both spatial stencils agree. Harmonic-band checks use the 64x160 rule
and cutoff-48 magnetic rate. They do not cover higher omitted harmonics
or replace the point checks. The global decrease is progress, not uniform
convergence. In particular, the better order-2 closed probe is not a
converged result.

The regional weak tests also agree: the order-3 relative residual is
3.13e-9 on its 40x96 solve rule and 2.16e-4 on a 64x160 check rule;
order 5 gives 4.40e-4 on that finer rule. A controlled order-3 re-solve
using 64x160 work changes state/rate energy time norms by only
3.34e-8/1.72e-7. The lower defects remain 4.101%, 4.907%, 9.549%, versus
4.099%, 4.909%, 9.551% before. Thus amplified work-integration error
does not explain this plateau. ``compare_work.py`` accounts for the
invertible QR coordinate change before comparing the histories.
See ``lower-complete-traces-work-control.json`` and the
``lower-complete-traces-p3-fine-work`` boundary, current, energy and
interface reports. Their trajectory hashes have been cross-checked.

Every combined-trace history has independent current and upper/lower
interface reports with its own trajectory hash. Current-contour errors
remain below 3.09e-6 for the state and 2.64e-5 for its ODE rate. Upper
electric differences decrease toward the curve. Some lower differences
are nonmonotone; the smallest order-5 differences are 1.63e-11 and
7.52e-12 in audit electric units. These finite-distance observations
are not a uniform interface limit.

``lower_energy_control.py`` reassembles all cross terms on the identical
trajectory without integrating another ODE. It reproduces the saved
cutoff-48 matrix. The order-5 cutoff-32 form is necessarily rank deficient:
288 native plus 850 regional scalar jumps cannot be represented by
32(32+2)=1088 harmonics. Its minimum eigenvalue is -3.30e-17 (numerical
zero), versus 8.33e-8 at cutoff 48. Although energy/rate increments on
this history are only 0.4435%/0.4522%, the coarse form is a **failed
integration control**, not an adequate resolution or a reason to
regularize. The solve driver now rejects this dimension mismatch.
The cutoff-48 algebraic budget closes but does not certify the boundary.

These remain optional audit paths, not production Simulation features.
The results do not justify declaring the strong boundary discrepancy
harmless or replacing it with a weaker acceptance test.

Verification for these changes: 168 relevant NumPy/fallback tests pass,
including manufactured trace continuity and derivative tests. Ruff and
strict Sphinx checks pass. No JAX production numerical path changed.

Lower closure: representation and redundancy audit
---------------------------------------------------

``lower-closure-summary.json`` joins the new polynomial/half-power
lower-interface trials and their same-history boundary, current, interface
and energy checks. These trials improve the representation but **do not
establish full lower-boundary convergence**. The older ``closure-summary``
below remains the comparison, not a validation of the new trajectories.

The following controls separate causes instead of changing the equations:

* Reintegrating all lower work on a common 40x96 and then 48x128 rule
  changes the unchanged-space state/rate energy time norms by only
  5.22e-9/2.62e-8. The lower errors remain 6.59%, 4.91%, 14.18%.
  Merely refining work quadrature does not fix the plateau. Prepared
  sources are interpolated within each region separately, retaining
  polar Fourier regularity; this is not fresh source integration.
* Conditional steady solves, with FAC and its lifting held fixed, improve
  when the potential space includes the two footprint sides and the
  common equatorial value/slope of the closed belt. These experiments
  cannot certify a coupled dynamic solution.
* Adding those functions on top of the old 150 bounded cap-potential
  corrections exposes a near-redundancy. The cutoff-32 energy fails
  positivity; the cutoff-48 solve has compensating potential amplitudes
  of order 0.1 and approximately 100% lower Faraday defects. This is a
  **rejected** assembly, not a successful refinement. An exact removal
  of the already represented SH component alone does not cure it.

The coherent replacement uses the new lower scalar-jump space *instead*
of those bounded cap-potential corrections. FAC, both half sheets, and
the cap/sheet residues required by transmission remain unchanged. No
small singular values, physical current modes, or residuals are removed.
The independent lower traces are C1 at the footprints; the two closed
legs share value and gradient at their equator. Cap powers include the
half-integer behavior in physical distance implied by the grazing source.

Write the scalar-potential jump as chi, with zero upper scalar trace.
In the audit units,

.. math::

   K_{\rm df}=n\times\nabla_S\chi,\qquad
   q_{\ell m}=-\frac{\ell(\ell+1)}{a(2\ell+1)}\chi_{\ell m},
   \qquad
   b_r(a)_{\ell m}=q_{\ell m}
      \left[1+\frac{\ell}{\ell+1}(a/R)^{2\ell+1}\right].

Here q is the decaying solid-harmonic coefficient, not the total normal
field. Green's identity gives the complete energy pairing

.. math::

   \langle b_\chi,b\rangle_{\rm gap+ball}
       =-\int_{r=a}\chi b_r\,dS.

The implementation retains this self-energy and every cross term.
Subtracting the SH component already in the space, followed by invertible
QR normalization, changes coordinates only. It is not spectral filtering.

With lower SH16, upper interface order 10, and unchanged currents:

.. list-table:: Re-solved lower-interface replacement histories
   :header-rows: 1

   * - Lower regional order
     - Evolved coordinates
     - Lower cap
     - Lower closed 0
     - Lower closed 1
   * - 2
     - 1575
     - 2.897%
     - 3.879%
     - 14.228%
   * - 3
     - 1675
     - 3.032%
     - 4.000%
     - 10.137%
   * - 5
     - 1875
     - 8.912%
     - 2.478%
     - 7.709%

These use direct current fields, the full ODE rates, and harmonic
continuation 64 for the new potential field. Orders 2 and 3 use fewer
evolved coordinates than the preceding SH24 trial (1711), but the remaining
errors still fail acceptance. The two spatial stencils agree. Restricting
the finer space recovers H and D to relative differences 1.62e-15 and
2.08e-15; state/rate energy time norms change by 0.00310%/0.0206%.
Small global changes again do not bound local derivative errors.

The order-5 follow-up is ``lower-replacement-p5.json`` and its same-prefix
boundary, current and interface reports. It improves the closed probes
but worsens the cap: this is **not uniform convergence**. Current-contour
errors remain below 3.09e-6/2.64e-5 and the algebraic energy budget below
6.14e-16. Its cutoff-32 energy has a minimum eigenvalue of 8.27e-14 versus
1.07e-7 at cutoff 48; the coarse time solve was stopped and is not a
convergence reference. No energy-cutoff uncertainty has been established
for order 5. Do not transfer the order-3 uncertainty to this trajectory.
The independent source-interpolation control again cannot explain its
closed-region defects.

A separate increase of the smooth lower space from SH16 to SH24, keeping
regional order 3 fixed, gives 9.555%, 3.210%, 8.742% lower defects
(``lower-replacement-s24-p3.json`` and its boundary report). This also fails
uniform improvement. Its currents, interfaces and algebraic energy have
been checked on that exact history, but a second energy cutoff has not.
Together these controls do not support simply increasing either basis
size as the fix. The cause of the remaining coupled boundary error is
not fully identified; neither continuum consistency nor inconsistency
can be inferred from these finite-space failures alone.

Both replacement spaces have positive energy and passive work at energy
cutoffs 32 and 48. On the identical cutoff-48 histories, the energy
increment is 0.4436% and the energy-rate increment 0.4522%; these are not
tail bounds. Algebraic budgets close within 1.56e-15. Independent current
contours remain below 3.10e-6 (state) and 2.65e-5 (rate). The order-3 upper
along-curve electric difference decreases from 1.65e-9 to 1.35e-10, and
the two lower differences from 5.81e-11/9.67e-11 to 4.12e-12/2.34e-12,
over the stored approach distances. These are finite-distance checks,
not a uniform pointwise theorem.

``lower-replacement-modal-control.json`` also evaluates the magnetic
rate represented by the energy cutoff, without replacing the direct
acceptance check. At order 3, its differences from direct evaluation are
11.89%, 1.10%, 0.444% at the three lower probes. The worst lower Faraday
error is 10.14% at the *last* probe: its magnetic representation mismatch
therefore cannot explain most of that error. The electric representation
remains a specific unresolved target, not a reason to relabel the
comparison as a different physical equation.

``lower_enrichment.py --logarithmic`` tests an additional physically
motivated term: a changing sheet has a logarithmic normal magnetic field;
the principal lower surface-curl operator acting on the scalar jump
therefore requires x^2 log|x| terms. Their scalar value and first derivative
vanish at the footprint. They add no electric jump or sheet width. This
local argument is checked by a manufactured Faraday solution, but it is
**not the complete cure**. ``lower-logarithmic-summary.json`` joins the
separately re-solved order-3 logarithmic history: its lower defects are
4.289%, 2.633%, 10.126%, and the near-grazing upper defect is 2.672%.
The worst lower defect is effectively unchanged. The associated magnetic
rate's finite-cutoff discrepancy is only 0.533% at that probe.

The logarithmic trajectory retains current-contour errors below 3.09e-6
for the state and 2.64e-5 for the rate. Its energy and energy-rate cutoff
increments are 0.4435% and 0.4522%, evaluated on that identical history,
with all cross terms. Upper and lower interface differences decrease at
the smallest tested approach distances. These successes do not override
the failed lower Faraday check.

``lower-logarithmic-source-interpolation-final.json`` checks a distinct
error source. Refining work quadrature cannot by itself validate the
source interpolant. On the exact logarithmic trajectory, direct probes
versus that interpolant change curl E by 0.747%, 0.00397%, 0.00434% of the
normal-rate time norm at the three lower probes. Thus this error matters
at the cap, but cannot explain the closed-region plateau. Both spatial
stencils give the same result. The direct acceptance residual is retained;
the interpolated result is diagnostic only.

The stiff logarithmic trial also exposed an audit runtime problem.
``trajectory`` now uses a dense scaling-and-squaring exponential for its
already dense generator, rather than repeated exponential-action products.
No physical modes, equations or output times change. On the completed
polynomial order-3 history, the full recomputation took 16.4 seconds and
agreed with the previous method to 1.30e-13/1.26e-9 in state/rate energy
time norms. Tests compare the solver with an independent ODE solution and
with exponential action for stiff, Hall-coupled modes. The focused suite
passes 160 tests (``lower-logarithmic-tests.xml``).

Current result: the total-upper-trace representation substantially reduces
the upper steady and dynamic defects. Consistent lower enrichment improves
some checks but does **not** establish uniform lower-boundary convergence.
``closure-summary.json`` joins the latest boundary, current, interface and
energy evidence by history hash. The lower closure remains unresolved;
neither the small energy changes nor the successful current checks override
that failure. No production feature gate has been lifted.

Boundary-adapted magnetic coordinates, 2026-10-15
------------------------------------------------------------

The original upper particular field and its unknown potential have large
curl-free traces that must cancel. Source integration alone does not remove
the residual: on one unchanged old history, independently refining the
near-grazing source integral from orders 24 to 32 to 48 leaves approximately
40.51%, 40.28%, 40.32% Faraday defects. Direct lower source refinements are
also too small to explain the lower failures. These controls are recorded in
``steady-source-control.json`` and the earlier source-control reports.

Use the **total** upper scalar-potential trace instead. In the audit's
normalized magnetic/current units,

.. math::

   g=-n\times b,\qquad \operatorname{div}_S g=j_r,\qquad
   \operatorname{div}_S K_{\rm cf}=-j_r,
   \qquad b_t=-n\times K_{\rm cf}+\nabla_S\Phi.

The surface Green inverse obtains :math:`K_{\rm cf}` directly from the
conserved endpoint currents. Closed currents contribute zero at the upper
sphere. This construction introduces **no radial conducting field line**.
The independent scalar trace retains the physical SH functions and C1
interface shapes. Its prescribed cusp supplies the full transmission jump:
the old Biot--Savart particular field supplied half, whereas the CF trace
supplies none. Consequently the explicit cusp is twice the old half-lifting;
the *total physical jump* is unchanged.

The correction to the particular field is a regular whole-ball potential.
It changes neither volume FAC nor lower sheet current, but its energy is
not zero. ``boundary_coordinates.py`` retains its self-energy and both
current/potential cross terms through Green's identity. This is a changed
finite approximation space, not a new boundary law or extra exterior state.
The harmonic cutoff controls its continuation and energy evaluation.
For the source's decaying exterior scalar potential, the identity
:math:`b_r=-(\ell+1)\psi/R` gives the corrected upper trace
:math:`b'_r=2b_r+\psi/R`. Direct normal source fields therefore require only
the smoother scalar expansion. Differences from explicit finite harmonic
continuation remain in the diagnostic uncertainty; they are not suppressed.

Lower free potentials now have zero scalar trace at the upper sphere.
Their regular correction leaves the lower sheet current unchanged. An
independent radial integral checks the complete self-energy and its pairing
with upper potentials, including the regular lower ball. The new source
tests also recover the analytic dipole :math:`j=B_0` field and conserved
endpoint-current moments at both spheres.

Lower work must use a common source-resolving rule
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``lower_work.py`` records two **rejected diagnostic alternatives**.
Squaring a degree-32/48 harmonic source reconstruction loses source--source
work. Keeping direct source--source work but replacing only the smooth
pairings can instead break discrete passivity: the degree-16 test gives a
minimum symmetric-work eigenvalue of -1.96e-10, and degree 24 fails to evolve
finitely. Neither alternative is adopted. The coupled driver now checks
passivity before time integration; it does not shift eigenvalues or remove
modes to make a failed quadrature acceptable.

The canonical ``closure-lower*.json`` runs use complete direct lower maps
on a 24x64 rule in each region/leg, with source integration order 16. Every
lower work term uses those same values and weights. Upper CF sources use
a 24x64 grid with source integration order 24 and work quadrature 48x128.
All three lower spaces retain the same order-10 upper representation,
FAC/sheet spaces and physical laws. Work and energy are prepared once and
reused during evolution from steady state.

.. list-table:: Independent Faraday errors on the same re-solved histories
   :header-rows: 1

   * - Lower potential degree
     - Upper near grazing
     - Lower cap
     - Lower closed, leg 0
     - Lower closed, leg 1
   * - 12
     - 4.236%
     - 4.075%
     - 13.297%
     - 16.154%
   * - 16
     - 2.394%
     - 5.992%
     - 10.818%
     - 8.876%
   * - 24
     - 2.636%
     - 6.329%
     - 4.908%
     - 14.197%

These are unmodified :math:`\dot b_r+\operatorname{curl}_S E` defects,
normalized by the noninitial normal-rate time norm. No steady residual is
subtracted for acceptance. Both lower spatial stencils agree closely.
The current upper CF probes use the smaller stencil only; they do not
inherit a two-stencil certification from old Biot--Savart probes.
At degree 24 the other three upper probes have errors 0.246%, 0.703% and
0.087%. The near-grazing steady curl falls from -3.286e-9 in the old
order-6 representation to -2.266e-11 in this new history, in B*/second.
Dynamic residuals remain even where the initial curl is small.

The smaller lower spaces are exact subspaces of the larger one: restricting
the new H and D recovers the preceding matrices. Nevertheless, small
energy-norm changes do not ensure accurate spatial derivatives. Degree
12 to 16 changes the state/rate time norms by 0.0253%/0.0960%; degree
16 to 24 changes them by 0.00887%/0.0572%. The nonmonotone pointwise lower
errors above remain a failed validation criterion.

The conditional ``closure-closed-potential-control.json`` adds 100
closed-current-shaped lower potentials with fixed FACs and direct work.
It also fails to improve all three lower probes monotonically. Those extra
objects/states are **not** added to the coupled model. Global resolution
and extra basis functions are not substitutes for identifying the missing
lower representation/integration accuracy.

Same-trajectory currents, interfaces and energy
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``closure-boundaries.json``, ``closure-currents.json``,
``closure-interface.json`` and ``closure-lower-interface.json`` reference
the canonical histories. The two interface reports use the degree-24,
energy-48 history; they are not borrowed from an earlier solve.

* Four independent finite-area Ampere checks stay below 3.09e-6 for the
  state and 2.64e-5 for its ODE rate across the three histories. Potential
  circulation vanishes analytically; the volume and delta-sheet enclosed
  currents are integrated independently.
* On the degree-24 history, the maximum upper along-curve electric
  difference decreases from 1.655e-9 to 1.343e-10 as chart distance falls
  from 0.02 to 0.00125. The two lower footprint differences decrease from
  9.68e-11 and 6.02e-11 to 4.27e-12 and 2.21e-12. The lower sequence is not
  strictly monotone at every intermediate distance. These are tested
  transmission limits, not a theorem over every longitude. Electric
  differences use the audit unit B* L / second.
* All canonical work forms are passive and energy metrics positive.
  Their algebraic energy budgets close to floating-point accuracy.
  On each identical energy-48 history, using energy cutoff 32 changes
  energy by about 0.4436% and its noninitial rate by 0.4522%. Every
  cross term and the lower ball remain; these increments do not bound
  the uncomputed tail.

**Conclusion:** the upper trace/cancellation problem has a clean
representation repair and substantially better results. The complete
lower closure and full electric reconstruction are not yet demonstrated
to converge. This is not full IGRF validation, nor evidence that the
continuum model must be changed. The fixed IGRF benchmark does not validate
a MAGE-driven history or the inertia-free approximation for all timescales.

The full targeted selection passes 125 tests. Nine focused identity tests
were rerun after the final sign/energy assertions. Ruff formatting/checks
and the strict documentation build are part of the final verification.
``closure-preparation-sources.tar.gz`` preserves the numerical preparation
code; final solve/verification sources are in ``closure-sources.tar.gz``.
NPZ data remain reproducible local outputs with hashes in the reports.

For a fresh canonical solve (choose a new output prefix)::

   audit_dir=docs/validation/igrf_interface_potential_audit_2026-10-14
   PYTHONPATH=.:src:../kompe/src python "$audit_dir/boundary_coordinates.py" \
     --history "$audit_dir/mixed-extended-p10-l48.npz" \
     --energy-prefix "$audit_dir/mixed-extended" \
     --sources "$audit_dir/boundary-current-q24.npz" \
     --lower-maps "$audit_dir/lower-direct-q24.npz" --lower-degree 24 \
     --output "$audit_dir/closure-repeat.json"

Use ``boundaries.py``, the preceding audit's ``currents.py``,
``interface_control.py`` and ``lower_interface.py`` on that exact saved
history. ``summarize_mixed.py`` verifies hashes, pairs energy cutoffs on the
same history and can compare nested lower spaces. The following sections
retain the preceding experiments, not current acceptance claims.

Mixed-shape work integration, 2026-10-15
------------------------------------------------------------

``work_integration.py`` reassembles the complete upper work and forcing,
then re-solves the coupled dynamics from steady state. It preserves
the saved QR coordinates, magnetic energy, lower load, current spaces
and all cross terms. Reassembling the original direct rule first checks
the embedding against the saved work matrix. Every integration rule
then describes the same physical trial fields, not a differently scaled
basis or a conditional fit with currents frozen.

Two numerical changes are needed:

* The integration substitution mu = sin(pi*t/2)^2 resolves endpoint
  logarithms and polar square roots. The new potential gradients,
  geometry, impedance and drive are evaluated directly at these nodes.
  An exact integral of ``|grad(mu^2 log(mu))|^2`` tests the rule independently.
* The prepared Cartesian source fields are interpolated on each cap
  separately. Write rho = sqrt(1-mu^2), and split a longitude trace into
  its even and odd half-turn parts. Interpolate the even part and the
  odd part divided by rho, then restore rho. This retains the known polar
  regularity instead of approximating a square root by polynomials.
  No Fourier mode is discarded when evaluating on a smaller check grid.
  Tests cover exact polynomial/Fourier fields, the Nyquist cosine,
  both interval endpoints and independent cap values.

Only source evaluation and integration change. No state variable,
sheet width, penalty, SVD cutoff, diagonal shift, residual subtraction
or new physical assumption is introduced. The prepared Green maps
are reused, so the experiment does not require another many-hour
full-field preparation. Work matrices are assembled once and reused
throughout each trajectory.

The canonical solve is ``polar-work-s24.json``: interface orders 2, 4, 6,
with 388, 438, 488 upper potential coefficients, respectively. Each is
re-solved with work rules 48x128 and 64x160. All use the same 24x64
source grid, source integration order 16 / 128 curve segments, energy
cutoff 48 and harmonic continuation 64. Source-grid order must not be
confused with the order of the Green integrals used to prepare it.

``polar-rule-comparison-p*.json`` evaluates both work rules on each
identical trajectory. Across the three spaces, the largest relative
magnetic-energy time-norm changes are 1.41e-12 for state and 2.66e-12
for rate; cross-rule normalized budget defects are below 3.3e-15.
This is strong work-quadrature agreement **for these source traces**.
It is not an independent certification of their source integration.

``polar-source-final-p6.json`` independently evaluates the same state
and ODE rate on the unused direct work grid and direct probe stencils.
The 24x64-to-16x48 source-grid electric error is approximately 1.01e-6
for state and 3.50e-6 for rate, compared with 5.37e-4 and 7.81e-4
without polar factoring. The reverse refinement also improves markedly.
These are weighted source-field norms, not total-field accuracy claims.
The additional order-4 source-grid re-solve, ``polar-work-s16-p4.json``,
changes state by 2.64e-6 and rate by 1.84e-6 in energy time norm.
Its near-grazing Faraday residual changes from 35.74% to 38.04% when
the source grid is refined. Crucially, the near-grazing source electric
curl interpolation error remains of order 1e-9 B*/s, comparable to the
total steady defect. Value accuracy alone does not certify derivatives.

.. list-table:: Same-trajectory Faraday checks after resolving work quadrature
   :header-rows: 1

   * - Interface order
     - Original upper probe
     - Near-grazing probe
     - Opposite-cap probe
   * - 2
     - 7.145%
     - 124.39%
     - 10.236%
   * - 4
     - 0.996%
     - 38.04%
     - 5.809%
   * - 6
     - 1.283%
     - 40.51%
     - 3.932%

The table uses the 64x160 work trajectories, continuation 64 and the
noninitial normal-rate time norms. The steady curls near grazing are
-8.788e-9, +2.004e-9, -3.286e-9 B*/s. Thus this is not merely a small
denominator or an initial time-differencing artifact. Work refinement
changes these results very little, but spatial convergence is still
nonmonotone. Lower-boundary residuals remain about 4.06%, 13.36%, 15.98%.

``polar-work-boundaries.json`` and ``polar-work-currents.json`` check
all six trajectories. The four independent current contours have
state errors below 3.084e-6 and rate errors below 2.623e-5. All energy
matrices are positive; their algebraic budgets close within 2.4e-15.
Evaluating energy cutoffs 32 and 48 on the identical new cutoff-48
histories changes energy by at most 0.4436% and its rate by 0.4522%.
All current--potential cross terms remain. These energy increments
are not bounds on the uncomputed tail.

``polar-work-interface-p6.json`` approaches the same grazing curve
from both caps on the order-6, 64x160 trajectory. Over the five times,
the largest total along-curve electric difference decreases from
1.626e-9 to 6.815e-11 as chart distance falls from 0.02 to 0.00125.
This supports the tested transmission limit, not a global theorem.
``polar-work-final-summary.json`` verifies the common history hashes
and joins the boundary, current, interface, source and energy evidence.

**Full model acceptance remains false.** The work-quadrature ambiguity
is separated from source and spatial error, not used to hide them.
The remaining numerical target is the near-grazing source/work and
spatial representation, followed by joint lower/upper boundary and
ribbon/electric convergence and an independent energy-tail estimate.
This experiment does not justify changing the physical boundary law
or claiming that the continuum equations are inconsistent.

``polar-work-sources.tar.gz`` preserves the solve sources, and
``polar-work-verification-sources.tar.gz`` the final verification code.
Prepared NPZ inputs are separate and identified by hashes in reports.
``work-rule*``, ``work-resolved*``, ``work-source16*`` and ``polar-source-audit*``
are intermediate controls, not alternative accepted solutions.
The source archive ``plain-work-sources.tar.gz`` preserves the
pre-polar-interpolation implementation for those controls.
The targeted identity/reconstruction selection passes 103 tests;
the final interpolation and boundary-rule files were rechecked with
48 passing tests. Ruff and the warning-as-error Sphinx build pass.

For a fresh solve, using the prepared inputs already in this audit::

   audit_dir=docs/validation/igrf_interface_potential_audit_2026-10-14
   PYTHONPATH=.:src:../kompe/src python "$audit_dir/work_integration.py" \
     --history "$audit_dir/mixed-final-p2-l48.npz" \
       "$audit_dir/mixed-final-p4-l48.npz" "$audit_dir/mixed-final-p6-l48.npz" \
     --source-order 24 --rules 48:128:endpoint_mu 64:160:endpoint_mu \
     --output "$audit_dir/polar-work-repeat.json"

Use ``boundaries.py``, ``currents.py`` from the preceding work audit,
``interface_control.py`` and ``source_interpolation.py`` on those saved
histories. ``compare_work.py`` requires identical magnetic coordinates
and energy; it checks both work budgets on both histories, not just
each assembly against its own ODE. ``summarize_mixed.py`` accepts the
resulting report paths and verifies the history hashes.

The following sections retain the earlier experiments.

Spatial representation and interface controls, 2026-10-15
------------------------------------------------------------

The regional-only replacement has a genuine approximation defect: on
the actual IGRF chart it no longer contains the original physical SH
functions exactly. Apex longitude is not generally the physical polar
azimuth, and adding chart polynomials is not the same as retaining
known harmonic functions. A conditional source decomposition makes
this visible: even the pure lower degree-12 potential leaves a nonzero
upper steady curl after cancellation in the regional-only space.

The new **experimental** mixed space retains all degree-16 physical SH
traces and adds only interface shapes. With mu = sin(chart angle), these
are signed powers of mu multiplying mu-squared Fourier traces, plus
independent mu-squared log(mu) traces on each cap. Every added value and
gradient vanishes at grazing. These functions permit a cusp/logarithmic
second derivative without changing the physical jump, rounding the
interface, moving a singularity or adding exterior physics. A QR
coordinate change handles near-overlap with the smooth harmonics;
it is invertible and drops no modes. The exact native SH continuation
is retained, and all other continuations and energy cross terms use
the same Green identities as before.

Six coupled histories were re-solved with interface orders 2, 4, 6 and
energy cutoffs 32, 48. Upper potential counts are 388, 438, 488, compared
with 499 for the preceding regional degree-10 space. The final reports
are ``mixed-final.json``, ``mixed-final-boundaries.json``,
``mixed-final-currents.json`` and ``mixed-final-summary.json``.
The summary verifies the history hashes, and evaluates both energy
cutoffs on each identical cutoff-48 trajectory.
``spatial-representation-sources.tar.gz`` preserves the final audit
drivers and PynaMIT/Kompe source snapshot. It is a source archive, not
a self-contained data bundle; prepared NPZ inputs remain at the paths
and hashes recorded in the reports. ``mixed-work*`` files are the first
run; ``mixed-final*`` repeat the solve after formatting and are the
canonical same-trajectory reports for this experiment.

.. list-table:: Mixed-space coupled Faraday errors, energy 48 / continuation 64
   :header-rows: 1

   * - Interface order
     - Original upper probe
     - Near-grazing probe
     - Opposite-cap probe
   * - 2
     - 7.84%
     - 168.31%
     - 10.76%
   * - 4
     - 0.280%
     - 33.97%
     - 10.02%
   * - 6
     - 2.54%
     - 178.00%
     - 2.10%

These are the same local noninitial rate-normalized time norms used
above. The smaller denominator near grazing is not the only issue:
the steady curls there are -1.1783e-8, -2.3579e-9, -1.2425e-8 B*/s.
Lower-boundary errors remain about 4.06%, 13.37% and 15.98%.
The favourable order-4 result must not be cherry-picked as convergence.
**The representation regression is repaired, but the plateau is not.**

On these same cutoff-48 histories, the four independent current contours
have errors below 3.084e-6 for state and 2.623e-5 for rate. All six energy
matrices are positive without shifts; their discrete budgets close at
floating-point precision. Changing the energy metric from cutoff 48
to 32 on an identical cutoff-48 trajectory changes energy by up to
0.4436% and its noninitial rate by 0.4522%. These are measured increments,
not unresolved-tail bounds or proof of electric reconstruction.

``interface_control.py`` tests the total electric field, not merely
the extra basis functions. At longitude 0.7 on the order-4 history,
the largest along-curve difference over the five times decreases from
1.88e-9 at chart distance 0.02 to 2.46e-10 at 0.00125. Both caps approach
the same geometric curve. This supports the tested transmission limit;
it is not a global interface proof or a substitute for surface Faraday.

Additional controls are retained rather than hidden:

* Refining the independent near-grazing volume/footprint source integral
  from order 24 / 256 segments to order 48 / 512 segments changes its
  steady curl by only 0.117%. This does not explain the large plateau.
* Source integration at selected direct work nodes is a distinct check.
  Order 16 / 128 to 32 / 512 changes electric values by up to 2.51e-10
  on the old trajectory, concentrated at the closest sampled latitude.
  This is a spot check, not a bound for the full work integral.
* Conditional trials include C0 matching, splines, and several C1
  enrichments. None demonstrates uniform improvement across probes.
  The QR comparison does not support roundoff as the principal cause.
* A finer conditional work rule with interpolated known fields changes
  the logarithmic mixed-space residuals appreciably. It is not a direct
  source-work validation. Thus the original regional-only work control
  cannot be used to certify integration of these new logarithmic shapes.

The reusable implementation remains in CPU validation tools. Production
``Simulation`` and Kompe are unchanged. The targeted identity and
reconstruction selection passes 99 tests. New tests check exact native
harmonic retention under chart rotation, scalar/gradient differentiation,
and both interface limits. Full acceptance remains false: the remaining
tasks are resolved work for the new shapes, joint spatial convergence
on both boundaries, full ribbon/electric reconstruction and an independent
energy uncertainty budget on an accepted common trajectory.

Regional-only representation and equations
------------------------------------------

Replace the old free regular upper harmonics with regional scalar
potentials on the actual upper-boundary charts. The two caps share scalar
value and first transverse derivative at grazing. Their independent
interiors have a mu-squared factor, so they add no extra interface jump.
The previously prescribed current/lifting fields remain unchanged.
Unlike the earlier conditional C0 trial, this trial imposes C1 matching.
It must therefore be assessed on its own results.

The new potential is continued as a regular harmonic field throughout
the gap and lower ball. It introduces no FAC or lower sheet current.
Pure decaying lower potentials replace the old two-boundary harmonic
coordinates without duplicating the new regular space. Every existing
FAC and sheet coordinate and its physical constraint is retained.

Green's identity gives the new energy blocks, including cross terms::

   psi = sum c_lm (r/R)^l Y_lm
   H_pp = R sum l ||Y_lm||^2 c_lm^T c_lm
   H_pj = R^2 sum ||Y_lm||^2 c_lm^T (Br_j)_lm

The positive-energy reduced equation is H xdot = -D x - f a(t), with
the existing smooth drive and steady initialization. No diagonal shift,
mode truncation of the solve, fitted Faraday correction or artificial
sheet width is introduced. Harmonic integration cutoffs are not new
physical coordinates. The regional upper trace and its harmonic
continuation must converge to the same field; this is checked separately.

Initial coarse-work results
---------------------------

Six coupled trajectories were solved: regional degrees 6, 8, 10, each
with energy integration cutoffs 32 and 48. Longitude degree is 12;
the regional scalar counts are 299, 399, 499. Work integration remains
the existing direct 16-by-48 rule for both boundaries. The lower potential
degree and current space are unchanged. All six physical energy matrices
are positive without regularization.

At energy cutoff 48 and continuation cutoff 64, the original independent
upper probe gives relative surface-Faraday errors 65.21%, 25.98%, 11.77%.
The previous smooth-harmonic candidate gave 45.93%. These are time norms
divided by each solution's normal magnetic-rate norm, not global errors.
Two fourth-order spatial stencil widths agree. No time differences are
used to estimate the magnetic rate.

The broader direct-source probes prevent interpreting that local trend
as uniform convergence. At cap leg 0, angle 0.015, longitude 0.7,
the absolute steady curls are -6.2521e-8, +1.1432e-8, -1.1693e-8 B*/s.
The earlier candidate gave +1.9011e-7 B*/s. The new relative dynamic
Faraday norms there are 848%, 164%, 169%; the denominator is small,
but the absolute residual also stops improving from degree 8 to 10.
At the opposite-cap probe the error is likewise nonmonotone.

The diagnostic decomposition r(t)-a(t)r(0) at the original probe gives
0.31% for degree 10; near grazing it gives 4.23%. This isolates the
changing part of the residual. Nothing is subtracted from the solution
or acceptance metric. The full residual remains the one that must pass.

The regional potential's upper tangential field differs from its degree-64
continuation by about 0.053% at the original probe and 0.185% near grazing
on the degree-10 history. Those are field-value checks, not a bound on
spatial derivatives. Changing continuation cutoff does not remove the
large Faraday residual.

On these same histories:

* Independent finite-area current contours have relative state errors
  below 3.1e-6 and rate errors below 2.63e-5, including separating sheets.
* The algebraic energy identity holds to floating-point precision. This
  is necessary but not an independent physical validation.
* Evaluating the cutoff-32 histories with the cutoff-48 energy changes
  energy by up to 0.446% and its nonzero rate by 0.474%. This is a measured
  increment, not a bound on the unresolved tail.
* Lower cap and closed-region Faraday errors remain about 4.1%, 13.4%
  and 16.0%. Refining only the upper potential does not fix them.

The four primitive identity tests plus boundary-work, spectral-energy
and ribbon tests passed (41 tests total). They establish local mathematical
contracts, not acceptance of the full IGRF solution.

Completed finer-work control
----------------------------

``prepare_work.py`` directly evaluates the upper source fields on a
24-by-64 work rule, without interpolating the singular source traces.
All 64 longitude checkpoints have been assembled into
``upper-q24-budget.npz``. Regional degrees 8 and 10 were each re-solved
with energy cutoffs 32 and 48. The lower work remains 16-by-48, so this
experiment isolates the upper work; it does not refine both boundaries.
The physical loads, source spaces, harmonic continuations, energy
matrices and initial steady-state prescription are unchanged.

At energy cutoff 48 and magnetic-continuation cutoff 64, the independent
surface-Faraday time norms give:

.. list-table:: Coarse versus fine upper work on separately re-solved histories
   :header-rows: 1

   * - Regional degree
     - Original probe, coarse / fine
     - Near grazing, coarse / fine
   * - 8
     - 25.9777% / 25.9635%
     - 163.864% / 164.114%
   * - 10
     - 11.7677% / 11.7528%
     - 168.799% / 168.669%

These are local time norms normalized by each solution's non-initial
normal-rate norm, not global relative errors. The small near-grazing
denominator is not the whole issue: its steady electric curls also
remain +1.14454e-8 and -1.16924e-8 B*/s for degrees 8 and 10, compared
with +1.14323e-8 and -1.16930e-8 before refinement. The opposite-cap
probe remains nonmonotone (9.77% and 16.24%). Lower cap and closed
probes remain about 4.07%, 13.37--13.38% and 15.99--16.00%.

``compare_work.py`` additionally evaluates both work rules on each
identical trajectory. It requires identical energy matrices, times,
coordinates and potential continuations, and reports the solution change
in the physical magnetic-energy norm. For degrees 8 and 10, respectively,
the relative state changes are 2.6801e-6 and 2.6884e-6; non-initial rate
changes are 1.7375e-6 and 1.7672e-6. The initial zero rate is not used
as a relative-error denominator. The maximum normalized energy-budget
defect when using the other work rule on the same history is 1.94e-9.
This is a measured quadrature increment, not a bound on every possible
remaining integration error.

The same-history checks retain the full FAC, separating sheets and all
magnetic-energy cross terms:

* All four physical energy matrices are positive, without a diagonal
  shift. Their discrete energy identities have relative defects below
  4.5e-15. These identities are algebraic, not independent Maxwell tests.
* On the two cutoff-48 histories, four independent finite-area current
  contours have maximum relative errors 3.084e-6 for the state and
  2.623e-5 for its rate. Including the cutoff-32 controls gives maxima
  3.459e-6 and 3.611e-5. Potential circulation is zero analytically;
  current integrals are evaluated independently of magnetic circulation.
* Re-evaluating each cutoff-32 trajectory with the cutoff-48 energy
  changes energy by up to 0.4456% and its nonzero rate by 0.4731%.
  This is an energy-resolution increment, not an unresolved-tail bound.
* Each new history has 33 boundary checks: the four original locations
  at two spatial stencil widths, three additional upper probes, and
  three magnetic-continuation cutoffs. Original stencil widths agree;
  the extra probes have one independently prepared stencil width.
  No magnetic time derivative is estimated by differencing samples.

The tested work refinement therefore does not repair the plateau.
Increasing this quadrature again is not supported as the primary fix.
The next unresolved question is whether the coupled spatial spaces and
their interface traces can satisfy Faraday consistently, separately from
work integration. This experiment does not yet identify which space or
trace needs changing. Full ribbon, total interface-field and broader
spatial convergence remain outstanding on these new histories.
Production acceptance stays disabled.

Sheet-quadrature failure and repair
------------------------------------------------------------

The failed filament integral had components up to about 2e5, while
one cancellation-sensitive component was only about 1.36. Componentwise
adaptive integration exhausted 10,000 subdivisions. This is not a
physical sheet thickness, a FAC singularity removal or an ODE failure.

Two preliminary approaches were rejected. A radial/tangential kernel
rewrite appeared to converge but disagreed with a 60-digit reference
beyond the small component's tolerance. Scaling the componentwise
quadrature solved the rounded reproducer but not the complete longitude
group. Neither approach remains in the sheet-field implementation.

The adopted calculation retains the original Cartesian kernel and
uses a max-norm filament integral. Importantly, this changes the
intermediate stopping criterion; it is NOT accepted merely because
that intermediate quadrature now succeeds. Its error is integrated
through the remaining physical source integral and charged to the
original final-field tolerance::

   e_inner_integrated = integral |flux(v)| e_filament(v) / (4*pi) dv
   e_total = 2*e_outer + e_inner_integrated
   e_total <= max(atol, rtol*max(abs(B_sheet)))

The Fourier profiles have magnitude at most one. The positive error
coordinate cannot cancel between longitudes or sheet legs. The two
outer terms cover the field and the integrated inner-error estimate.
Exceeding this budget raises an error; no automatic tolerance relaxation
or fallback is used. These are numerical error estimates, not rigorous
bounds on geometry or the whole physical model.

For the previously failing longitude group, rtol=2e-8 and atol=2e-10
give a combined estimate 1.360e-9 against a requested tolerance 4.715e-9.
Four-times-tighter tolerances give an estimate 3.420e-10 and change the
field by only 3.57e-15. Independent joint two-dimensional integration
over the actual sheet converges in 1465 subdivisions and agrees within
1.10e-12. Its own maximum componentwise estimate is 3.07e-10. This
validates the repaired integral on the failing group, not the pending
fine-work solve or the full IGRF model.

The full sheet/current/boundary and potential regression selection
passes 59 tests, including an analytic near-filament test and a negative
control that rejects excessive integrated inner error. The implementation
does not change geometry, source profiles, regularization or resolution.

Each completed longitude is now saved atomically under ``*.parts/``.
Resume checks the input options and source hashes and refuses mismatches.
Only a complete set can be assembled into the global table. Explicit
``--longitude-indices`` prepares selected independent groups without
publishing a global result, permitting parallel preparation safely.
The previously failing group 20 and all remaining groups completed;
the three preparation batches exited successfully. Global assembly
verified every checkpoint's sample coordinates and input provenance.

``sheet-failure.json`` records the initial reproduction;
``sheet-precision.json`` records the 40/60-digit component check;
``sheet-budget.json`` records the completed budget/refinement tests;
``sheet-joint-report.json`` records the independent comparison and the
exact original joint-integral producer source. The cleaned
``sheet_joint.py`` implements the same calculation with an explicit
output path. These checks do not subtract residuals from the solution.

Reproduction and records
------------------------

Use PYTHONPATH=.:src:../kompe/src and the configured numerical environment.
Run from the repository root, using fresh output names::

   python docs/validation/igrf_interface_potential_audit_2026-10-14/coupled.py \
       --prepare-only --output /tmp/continuation.json
   python docs/validation/igrf_interface_potential_audit_2026-10-14/coupled.py \
       --harmonics /tmp/continuation.harmonics.npz \
       --radial-degrees 6 8 10 --energy-degrees 32 48 \
       --output /tmp/coupled.json
   python docs/validation/igrf_interface_potential_audit_2026-10-14/boundaries.py \
       --history /tmp/coupled-p10-l48.npz --output /tmp/boundaries.json
   python docs/validation/igrf_interface_potential_audit_2026-10-14/prepare_work.py \
       --output /tmp/upper-q24.npz
   python docs/validation/igrf_interface_potential_audit_2026-10-14/coupled.py \
       --harmonics /tmp/continuation.harmonics.npz --upper-work /tmp/upper-q24.npz \
       --radial-degrees 8 10 --energy-degrees 32 48 \
       --output /tmp/fine-work.json
   python docs/validation/igrf_interface_potential_audit_2026-10-14/compare_work.py \
       --coarse /tmp/coupled-p10-l48.npz --fine /tmp/fine-work-p10-l48.npz \
       --output /tmp/work-comparison.json
   python docs/validation/igrf_interface_potential_audit_2026-10-14/boundaries.py \
       --history /tmp/fine-work-p10-l32.npz /tmp/fine-work-p10-l48.npz \
       --upper-probe 0 docs/validation/igrf_interface_potential_audit_2026-10-14/igrf-upper-direct-0-0.015.npz \
       --upper-probe 1 docs/validation/igrf_interface_potential_audit_2026-10-14/igrf-upper-direct-1-0.08.npz \
       --upper-probe 0 docs/validation/igrf_interface_potential_audit_2026-10-14/igrf-upper-direct-0-0.8.npz \
       --output /tmp/fine-boundaries-p10.json
   python docs/validation/igrf_work_resolution_audit_2026-10-14/currents.py \
       --geometry docs/validation/igrf_trace_audit_2026-10-13/geometry.npz \
       --maps docs/validation/igrf_work_resolution_audit_2026-10-14/current-contours.json \
       --history /tmp/fine-work-p10-l32.npz /tmp/fine-work-p10-l48.npz \
       --output /tmp/fine-currents-p10.json

Repeat the comparison, boundary and current commands for degree 8.

The focused quadrature checks can be repeated separately::

   python docs/validation/igrf_interface_potential_audit_2026-10-14/sheet_quadrature.py \
       --full-sheet --output /tmp/sheet-budget.json
   python docs/validation/igrf_interface_potential_audit_2026-10-14/sheet_precision.py \
       --output /tmp/sheet-precision.json
   python docs/validation/igrf_interface_potential_audit_2026-10-14/sheet_joint.py \
       --output /tmp/sheet-joint.npz

``coarse-work.json`` and ``refined-space.json`` identify the six histories
and their energy checks. ``broader-boundaries.json`` records all four
boundary locations plus three additional direct upper probes, and all
three continuation cutoffs. ``currents-p6-p8.json`` and ``currents-p10.json``
record the independent contour checks. JSON reports retain input hashes;
NPZ numerical checkpoints are ignored by Git. Additional upper probe maps
were copied from the preceding direct-source investigation (order 24,
256 curve segments); their hashes are included in the new boundary report.
The final script formatting/docstring edits and the renaming of a local
degree variable do not change the numerical experiment; original run
hashes remain unchanged rather than being rewritten after the fact.

``fine-work.json`` records the four new histories and their energy
checks. ``fine-boundaries-p8.json`` and ``fine-boundaries-p10.json`` use
those exact histories; ``fine-currents-p8.json`` and
``fine-currents-p10.json`` check the same states and ODE rates.
``work-comparison-p8.json`` and ``work-comparison-p10.json`` retain the
same-trajectory work budgets and coarse/fine solution differences.
The history hashes agree across all these reports; no older trajectory
is substituted for a missing check of a new one.

Recent boundary and energy controls
------------------------------------

Archived from the working README on 2026-10-19. These controls retain
their original wording, including historical uses of “current”. The
short README and main validation note define the present status.

Earlier paired-source repairs and controls
-------------------------------------------

The paired-source controls predating ``-rotation-coupled`` contain a
now-repaired work-update mismatch: the old transmission gradient was
rotated before interpolation when subtracting its work, although the
original assembly rotates after interpolation at the target point.
``interpolate_lower_current`` now preserves that original load contract.
The new scalar-source load and all physical equations are unchanged.
Keep the older reports as diagnostic controls, not accepted updated
steady solutions. A manufactured regression compares the current
evaluator against the original tensor-grid assembly and distinguishes
it from the noncommuting, prematurely rotated field.
The rotation-only repair changes the worst fresh lower curl from
0.10548% to 0.10492%, not a removal of the plateau.

The earlier common-work driver rebuilds all lower potential/potential and
potential/current blocks on one common rule, instead of retaining old
potential quadrature. These entries are replaced, not incremented.
Only the current/current block uses a lower-work difference, because
it also contains the unchanged upper-boundary contribution. There is
no change in physical coordinates, Hall sign or magnetic energy.
This separates the interpolation-order repair from inherited work
integration errors. ``-rotation-coupled`` is the control before this
common-quadrature reassembly.

The completed four-knot control is
``closed-local-k4-paired40-v128-common-work.json``. Its algebraic
residual is 1.22e-15. ``-common-work-checks.json`` independently
integrates the lower equations at orders 24 and 32, giving relative
dual-work residuals 2.83e-9 and 2.85e-9, versus 2.186e-7 before repair.
Potential/current action discrepancies fall from about 1.2e-6 to
below 3e-9. The symmetric scaled condition number stays 3.46e7;
no regularization or mode deletion produces that improvement.

At closed angle 1.3 the two ring curl measures become
0.14938%/0.13875%, versus 0.16762%/0.15160% before repair. The worst
fresh pointwise curl instead increases to 0.11386%, from 0.10548%.
Direct current-continuity defects remain below 5.2e-7 of current/radius.
This fixes a demonstrated assembly inconsistency, not the complete
boundary/spatial convergence problem. The new state still lacks a
matching full magnetic energy and dynamic/interface validation.
Old enrichment cross matrices are no longer read: all their lower
potential entries are assembled anew. Replacing that initialization
reproduces the completed work matrix exactly.

``closed-local-k4-paired-operators40-v128`` prepares all current and
transmission source columns on the 24-by-128 grid. Its scalar archive
retains the full operators, not just one state. The pre-repair solve
is ``closed-local-k4-paired40-v128-coupled``. Both Hall cross blocks
and the complete current-current work are reintegrated; no physical
coordinate or source is removed. Algebraic residual: 2.37e-15.

This is **not closure convergence**. The worst sampled fresh lower
curl changes from 0.10435% with 64 longitudes to 0.10548% with 128.
The closed angle-1.3 ring values in the corresponding ``-rings.json``
reports change from 0.16885%/0.15030% to 0.16762%/0.15160%.
The ring measure is ``INNER*norm(curl E)/norm(E)``. It is not a
relative electric-field error or a global area-weighted residual.

``source_boundary_rings.py`` checks this new saved state and its exact
source tables, including the added potentials. It differentiates
covariant E: ``curl(E)*area = d_angle(E_v) - d_v(E_angle)``. Halving
the transverse step checks differencing; Fourier longitude derivatives
and the complete power spectrum separate directional errors. A
manufactured gradient-plus-rotation test checks sign, metric and order.
The regional longitude cutoff is not a cutoff of the entire trial:
native geographic harmonics also contribute in the apex chart.
``--work-orders 24 32`` also reintegrates every retained lower-potential
equation, separates potential/current action errors, and measures
conditioning in the symmetric work metric. It sums physical loads
before integrating the total residual. A conditional fixed-FAC work
correction tests amplification; no corrected state is saved or promoted.
On the pre-repair 128-source state this residual is 2.186e-7, despite
the 2.37e-15 algebraic residual. The two action errors are about 1.2e-6
and partly cancel. The conditional correction improves one angle-1.3
curl and worsens the other. It is not a coupled solution or a closure
convergence claim. See ``-work-checks``, ``-work-components`` and
``-work-correction`` for the detailed controls.

Reproduce the ring check with a fresh output path::

   audit_dir=docs/validation/igrf_interface_potential_audit_2026-10-14
   PYTHONPATH=.:src:../kompe/src VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
     python "$audit_dir/source_boundary_rings.py" \
     --steady "$audit_dir/closed-local-k4-paired40-v128-common-work.json" \
     --work-orders 24 32 \
     --output /private/tmp/igrf-paired-source-rings.json

These are steady checks. No matching ``H`` or dynamic history is
supplied; do not evolve the coefficients with the reference energy.
``common-work-final-tests.xml`` records 211 passing focused tube,
boundary-source/work, potential and spectral tests.

Source-conforming energy quadrature
-----------------------------------

``potential_energy_quadrature.py`` tests the singular source integral
on the actual unresolved lower-potential direction. It uses the
positive scalar-difference form on Duffy panels split at the probe
and existing spline knots. There is no harmonic cutoff in this source
integral, no omitted diagonal and no smoothing. Both legs and both
regions contribute, with physical areas from the same geometry.
The default is a local integration check, not a new energy matrix or
history. ``--observation-grid ORDER LONGITUDES`` additionally integrates
the density over the whole lower sphere. Observation order is per
existing spline interval; it adds no model coordinates. Source and
observation refinement are separate controls. Reports mark incomplete
observation sums explicitly and publish energy only after all points
are integrated.

Scalar-only evaluation skips derivative bases and duplicate geometric
Jacobians. A representative order-8 source integral takes 0.80 s versus
2.23 s before this change, with identical values. The batched source
integrator also reuses identical endpoint-vertex panels at each
longitude. This local dictionary is owned by one integration with fixed
geometry, amplitudes and order; it is cleared when longitude changes.
There is no persistent cache, new field object or source interpolation.
Tests compare mixed/reordered batch results bit-for-bit with fresh
single-probe evaluations, and recover the full analytical dipole Gram
matrix after both source and observation integration.

``joint-energy80-duffy-global-o2-v32``, ``-o4-v32`` and ``-o4-v64``
record complete observation sums at fixed source order 8. The Gram
values are 6.680265812e-6, 6.522481714e-6 and 6.926673252e-6. The last
longitude refinement changes the answer by 6.20%, so this is NOT
global convergence and no value is used to modify a trajectory.
All three reports identify the same diagnostic direction. Add
``--observation-grid 4 64`` to the command below to reproduce that
observation rule with a fresh output path.

``source_potential_integrals`` now yields the scalar, normal B and an
optional positive energy density. Normal B uses the scalar Green
kernel with an exactly subtractable tangential degree-1 reference;
source gradients are unnecessary. The normal-only default supports
matrix assembly through -integral(chi_i*Br_j), rather than computing
a dense Gram product on every source panel. The CLI computes both
forms as independent quadrature checks. An upper reflection and all
current pairings remain separate, required parts of full energy.

``joint-energy80-scalar-normal-probes.json`` gives the new operator's
source-order check on the actual unresolved IGRF potential: the
largest relative 16-to-24 change at four probes is 1.59e-6. This is
not a full energy or dynamic solve. Harmonic eigenvalue, gauge,
radius, gradient-Green and complete dipole-Gram tests independently
verify the operator. ``scalar-energy-tests.xml`` records 185 passes,
including scalar-gauge independence of the energy report. That report
keeps the normal-flux defect visible rather than projecting it away.

``joint-energy80-continuity-duffy-density.json`` records orders 8, 12
and 16 at four probes. The maximum relative change from 12 to 16 is
7.15e-5. The report identifies the input history, diagnostic direction,
source code and physical probe coordinates. Its density is for the
complete selected scalar, not its high-harmonic tail. Do not compare
it directly with a previously reported total tail energy.
The ``-verified.json`` report repeats orders 16 and 24 with an explicit
coefficient hash; the largest change is 6.06e-6. These are quadrature changes, not certified
error bounds or an assembled total magnetic energy.
``joint-energy80-continuity-density-products.json`` evaluates exactly
the same source integral using fixed grids. At transverse order 16,
the largest sampled error is 48.28% with 128 longitudes and 7.27%
with 256. This directly isolates the near-diagonal integration error;
there are no coincident pairs to omit at these off-grid observations.
Its coefficient hash matches ``-verified.json`` exactly.

Reproduce with a fresh output path::

   audit_dir=docs/validation/igrf_interface_potential_audit_2026-10-14
   PYTHONPATH=.:src:../kompe/src VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
     python "$audit_dir/potential_energy_quadrature.py" \
     --history "$audit_dir/joint-native32-energy80-continuity.npz" \
     --source-orders 8 12 16 \
     --output /private/tmp/igrf-potential-density.json

For the fixed-grid diagnostic, use an empty ``--source-orders``
followed by ``--product-grid 8 128``, ``--product-grid 16 128`` and
``--product-grid 16 256``. An empty source-order list skips Duffy work;
it does not select a different physical potential. The saved direction
hash distinguishes a true fixed-vector comparison from a newly
selected weak direction.

The independent tests derive the degree-1 density using the degree-1
and degree-2 harmonic eigenvalues; they check all cross terms, gauges,
radius scaling and chart measures. Global observation convergence for
the actual trial, upper reflection, current/potential pairings and a
matched trajectory are still needed. Rejected product-rule controls
remain historical evidence, not assembly alternatives.

Local potential refinement: steady controls only
------------------------------------------------

``closed_green_potential.py --closed-knots ... --coupled`` adds nested
closed-belt scalar potentials and re-solves all original currents and
potentials. It does not remove FACs or separating sheets. The added
functions have zero value and first derivative at both closed-belt
ends; their currents are exactly ``n cross grad(chi)``. Knots are mesh
subdivisions, not a smoothing length. Omitting ``--coupled`` holds the
saved physical currents fixed and solves only the lower potential.
Omitting ``--closed-knots`` selects the earlier Green-shape control.

``closed-local-k2/k4/k5/k6-coupled-q16`` and
``closed-uniform-n8-local-basis-q16`` compare local and uniform refinement.
At closed angle 1.3, four local knots reduce the two ring curl measures
from 0.784%/0.872% to 0.1961%/0.1823%. Those measures are
``INNER * norm(curl E) / norm(E)``, not relative field errors.
Six knots plateau at 0.1815%/0.1798%, with some smaller errors worse.
The same 392 added coordinates spread uniformly give 0.4900%/0.4567%.
The additional knot at 0.8125 in the five-knot trial improves some
other rings, but does not establish uniform convergence either.

``closed-local-k4-coupled-q20`` controls work quadrature and performs
fresh order-32 source integration at one closed line. It confirms both
the improvement and a remaining physical steady curl. See the main
validation note for the normalization and detailed numbers. These
controls do not assemble magnetic energy, evolve a trajectory or
establish dynamic/interface/energy acceptance. The retained reference
history is unchanged.

Reports retain hashes of the input history and source files, both
directions of the new Hall work, algebraic residuals and off-grid
curl/electric samples. The NPZ ``state`` contains the updated original
3669 amplitudes; ``added`` contains the extra potential amplitudes.
``reference_state`` is the original steady state. These are **not**
ordinary trajectory archives: no ``H``, time or magnetic rates are
supplied. Their amplitudes must not be combined with the old energy
matrix or interpreted using only the original boundary functions.

Reproduce with fresh output paths (the driver refuses overwrite)::

   audit_dir=docs/validation/igrf_interface_potential_audit_2026-10-14
   PYTHONPATH=.:src:../kompe/src VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
     python "$audit_dir/closed_green_potential.py" \
     --history "$audit_dir/joint-native32-energy80-continuity.npz" \
     --closed-knots .875 .9375 .96875 .984375 --coupled \
     --work-order 20 --longitudes 192 --probe-source-order 32 \
     --output /private/tmp/igrf-closed-local-check.json

Use ``.125 .375 .625 .875`` instead for the uniform comparison.
Dense coordinate maps are applied after work integration, not at each
sample. Knot-aware quadrature integrates the new pieces separately.
The focused tests include independent scalar derivatives, zero endpoint
traces, zero added FAC, nested-space completeness and equivalence of
the raw/saved coordinate representations.

``local-refinement-tests.xml`` records 171 passing focused tests.
The earlier ``closed-uniform-n8-coupled-q16`` used broader hierarchical
splines spanning the same space. The local-basis re-solve agrees in
ring electric fields within 5.33e-9 relative, while avoiding the
unnecessary near-dependence exposed by independent knot-insertion tests.
Use the new report when interpreting amplitudes with the current code;
do not mix the old added coefficients with the new local basis.

Source compatibility: fixed-state controls
------------------------------------------

``steady_source_check.py`` separates source quadrature/interpolation
from the solved potential space. It reads the same retained history
and, optionally, a ``--refinement`` coupled steady report. It changes
neither amplitudes nor physical equations. The direct comparisons use
freshly integrated sources and identical free potentials. The
``--scalar-grid-orders`` comparison instead integrates the CF scalar
potential and its gradient together, then compares scalar-only and
value-plus-slope (Hermite) interpolation. It checks curl, FAC continuity
and scalar trace agreement across the footprints; zero curl is not
sufficient for acceptance. This does not rebuild energy or evolve.

The logarithmic Green singularity uses analytic product-integration
weights in the Duffy coordinate. No source is clipped, shifted or
smoothed. The matching change in ``cap_potential_array`` applies to
the lower transmission scalar as well. Existing NPZ source tables
retain their old integrals; changing the evaluator does not repair
them automatically. Independent tests cover an exact log integral,
scalar/current identities, both source legs, amplitude scaling and
high-longitude quadrature refinement without deleting any current.

Earlier controls ``closed-local-k4-source-compatibility`` use ordinary
scalar quadrature. ``closed-local-k4-source-log16/log24`` add the log
weights but their Hermite comparison still uses old order-16 gradient
samples. This mismatch worsens some closed-belt continuity errors.
They are diagnostic evidence, not recommended configurations.
``closed-local-k4-source-slope24`` evaluates values and gradients with
the same order-24 rule. See the main note for the measured improvement
and the still-failed steady closure. The current driver always uses
matching source orders; there is no option to mix old derivative data.
``closed-local-k4-source-slope32`` completes the finer comparison and
checks scalar footprint agreement. ``closed-local-k4-source-divergence32``
adds the original component-interpolated current continuity baseline.
Together they show that the scalar candidate is not uniformly better:
zero CF curl and smaller trace jumps do not remove every FAC-divergence
error. The main note gives the mixed probe results. Do not promote this
candidate as a complete closure repair.

With prepared parent files available, reproduce with fresh outputs::

   audit_dir=docs/validation/igrf_interface_potential_audit_2026-10-14
   PYTHONPATH=.:src:../kompe/src VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
     python "$audit_dir/steady_source_check.py" \
     --history "$audit_dir/joint-native32-energy80-continuity.npz" \
     --refinement "$audit_dir/closed-local-k4-coupled-q20.json" \
     --source-order 32 --scalar-grid-orders 24 \
     --output /private/tmp/igrf-source-compatibility.json

The accompanying ``.scalar24.npz`` stores the quadrature geometry,
``potential`` and independently integrated ``current``. Older log-only
archives contain no ``current`` array. JSON records input/source hashes,
the interpolation type and the current-over-radius or field-over-radius
normalizations used in each check. All reports explicitly retain
``full_model_accepted: false``. They must not be combined with the old
energy certificate to claim a newly validated trajectory.
``source-compatibility-tests.xml`` and ``source-energy-contract-tests.xml``
record 210 and six passing CPU audit tests respectively. The strict
Sphinx build and Ruff checks also pass; none is a physical acceptance
criterion for a new trajectory.

Paired current and transmission reconstruction
----------------------------------------------

The source checker now integrates both scalar potentials and their
independent gradients. Transmission weights multiply the physical source
inside the Green integral, not its evaluated gradient. The additional
columns carry no FAC. Separate signed checks report CF continuity and
the divergence of the rotated transmission gradient; cancellations in
their total are not accepted as evidence for either identity.

``closed-local-k4-paired32`` confirms this cancellation at a closed
probe: CF continuity -1.0345e-4 and old transmission divergence
+1.1521e-4 nearly cancel. Scalar transmission reduces the latter to
2.06e-11. The CF Poisson defect and steady electric curl remain.
See the main validation note for signed normalization and limitations.

``--reuse-scalars REPORT`` can reuse the hashed CF samples from the same
steady state, source order and grid while preparing the transmission
potential. ``--prepare-operators`` instead prepares all existing current
and transmission columns, not just a contracted state. These archives
retain ``current_amplitudes``, ``transmission_amplitudes`` and the column
split ``current_columns``. Their scalar and gradient arrays share the
same quadrature. In full-operator calculations the Green kernel is
contracted with raw source profiles before the dense state embedding;
small state/rate batches can instead be contracted before integration.
No modes are discarded by this operation ordering.
Combining both options extends a completed operator table to a nested
longitude grid: shared sample rows are copied only after checking their
geometry, source coordinates and hashes. Only new longitudes are
integrated. This is exact sample reuse, not interpolation of the old
table onto a finer grid.

``source_work_refinement.py`` consumes a completed operator-preparation
report and re-solves the same coupled steady trial. It changes the
lower resistance work by the exact bilinear-form difference, retaining
both Hall directions and the current--current term. It now replaces
the whole lower potential block on the same rule. The upper boundary
and drive are unchanged. Independent direct Green
probes then assess the new solution. The driver does not regularize a
failed passive form, assemble magnetic energy, or evolve with the old
energy matrix. Its successful execution is not full-model acceptance.

``closed-local-k4-paired40-coupled`` is the completed order-40,
24-by-64 source-table solve. It retains every FAC/sheet/potential
coordinate and passes the passive-form check without regularization.
The worst tested lower curl decreases from 0.1683% to 0.1043%; some cap
errors increase. Direct current continuity reaches at worst 5.18e-7
relative to current over radius. Thus the source identity repair is
useful but not sufficient. This archive contains updated work, not
matched energy or dynamics.

The archived fixed-FAC control re-solved only the lower free potentials;
FACs, sheets and upper potentials stayed fixed. Its former
``--conditional`` driver option has been removed: the active driver
always solves the complete coupled system. The independent work checker
still measures fixed-FAC corrections without saving a new state.
``closed-local-k4-paired32-conditional`` improves the largest
tested direct lower curl from 0.168% to 0.104%, but worsens some smaller
cap errors. It stores only the lower-potential work and source RHS
change, not a complete updated evolution matrix. This is a historical
causal control, not a new coupled equilibrium or trajectory.

The source checker also accepts ``--ring-longitudes 128`` to compare
Fourier differentiation of freshly integrated scalar values with their
independently integrated longitude derivatives at 32, 64 and 128
samples. It saves both rings and all derivatives. There is no transverse
interpolation, source-mode deletion or re-solve in this check.
``--scalar-longitudes`` controls the full scalar sampling grid separately
from the physical current space and source quadrature order.

``closed-local-k4-ring128-verified40`` is the completed ring study.
At the closed 1.3/leg-0 ring, the CF derivative discrepancy decreases
from 1.181e-5 to 2.326e-9 between 64 and 128 samples; at cap 0.15/leg 0
it decreases from 6.851e-6 to 1.301e-10. The physical source space and
order-40 source quadrature are fixed. This demonstrates sampling
convergence for these derivatives, not convergence of the steady solve.

``transverse_source_check.py --sources REPORT`` separately tests angle
derivatives on a meridian and its antipode. This retains the even/odd
polar factors without longitude interpolation at the two meridians.
First and second scalar derivatives are compared with independently
integrated Green gradients on unchanged steady amplitudes. It writes
its own sample archives and does not modify an evolution matrix.
``closed-local-k4-transverse40`` records the 24/48-node comparison:
closed-region curvature errors are already small at 24 nodes, whereas
the smaller cap curvature errors improve with 48. The main note gives
the separate errors and reference-differencing limitation.

``paired-source-final-tests.xml`` records 215 passing focused tests for
the current source and work implementation. The six independent
source/energy contract tests remain recorded in
``paired-source-energy-tests.xml``. These are implementation checks,
not a same-trajectory physical acceptance certificate.

Reproduction commands (use fresh output names)::

   audit_dir=docs/validation/igrf_interface_potential_audit_2026-10-14
   PYTHONPATH=.:src:../kompe/src VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
     python "$audit_dir/steady_source_check.py" \
     --history "$audit_dir/joint-native32-energy80-continuity.npz" \
     --refinement "$audit_dir/closed-local-k4-coupled-q20.json" \
     --source-order 40 --scalar-grid-orders 24 --prepare-operators \
     --output /private/tmp/igrf-paired-operators.json

   PYTHONPATH=.:src:../kompe/src VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
     python "$audit_dir/source_work_refinement.py" \
     --sources /private/tmp/igrf-paired-operators.json \
     --work-order 20 --longitudes 192 --probe-order 40 \
     --output /private/tmp/igrf-source-work.json

Rejected single-space controls
------------------------------

``native_potential_trial.py`` tests one SH lower free-potential space
while retaining all physical currents, tied interface liftings and upper
coordinates. Degrees 32, 40 and 48 were independently re-solved/evolved;
their boundary curls deteriorate despite well-resolved finite energy.
``regional_potential_trial.py`` instead retains the raw, exactly
gauge-free regional space and undoes its overlap subtraction. It also
deteriorates and was not evolved. Neither is a supported replacement
or the current accepted history. Their reports have prefixes
``native-only`` and ``regional-only``. See the validation note for the
matched probe comparison and the independent degree-48 energy check.

``consistent_potential.py`` retains all reference coordinates but
defines the free lower potential by the same degree-80 coefficients
at the boundary and in magnetic continuation. It changes no FAC,
separating sheet, tied lifting or upper boundary. The ``consistent-free80``
steady/dynamic controls also fail: local steady curl worsens to
97.86%/64.52% at closed angle 1.3, although their independently integrated
finite energy agrees within 6.7e-15. Do not promote this trial or use it
to justify truncating physical current loads. It isolates the limits of
making the existing cutoff consistent, not an accepted model repair.
The same-trajectory energy and ring reports use the matching history.
``consistent-free80-weak.json`` finds a genuine within-band improvement
in lower Faraday (1.914% to 0.3724% through degree 80), but does not
bound higher harmonics or excuse the failed local curls. Independent
orders 80/96 reproduce retained free-potential work to 8.54e-10 and
total power to 3.5e-15. Quadrature is not the explanation for this
candidate's remaining spatial error. Its history SHA256 is
``abef8cbdb02aab507cd3ecbc04332261b42cd3d19efbee66dbbf96943def0dd3``.

Current path
-------------

* ``boundary_coordinates.py`` expresses the independent upper scalar
  trace and assembles all lower-work pairings on one physical rule.
* ``lower_enrichment.py`` adds independent lower C1 potentials and uses
  gauge-independent harmonic projection with same-rule overlaps.
* ``upper_projection.py`` controls the upper projection independently,
  reassembles all its energy cross terms and re-solves the same space.
* ``lower_work_control.py`` refines every lower-work pairing with the
  physical trial and energy held fixed. ``current_space.py`` isolates
  nested radial FAC trials without removing separating sheets.
* ``geometry_control.py`` checks exact separator derivatives, polar
  collapse, chart orientation and independent field-line traces.
* ``steady_geometry.py`` isolates the geometry and boundary closure
  without a volume-energy matrix. ``closed_current_space.py`` then
  adds only closed-line FAC modes, with both Hall cross-work directions.
  ``steady_longitude.py`` separates angular curl and endpoint-mapping
  residuals on off-grid rings; it does not feed residuals into the solve.
  ``steady_native.py`` inserts ordinary lower harmonics while preserving
  every current, regional potential and retained matrix block.
  ``cap_current_space.py`` adds bounded, zero-residue cap FAC profiles,
  retaining the complete globally balanced current space and both
  endpoint loads. It isolates cap radial resolution with ten then twenty
  additional coordinates, without a new physical constraint.
* ``trace_energy.py`` assembles the corrected-geometry energy using one
  shared raw current family and scalar boundary traces. Only the
  current--current block needs volume integration; all potential cross
  terms and the lower ball remain. ``trace_checks.py`` checks the saved
  trajectory with direct boundary sources and independently integrated
  ribbons, evaluating multiple magnetic cutoffs without re-solving.
  It also reintegrates boundary work on finer surface rules, holding
  source traces fixed. ``trace_energy_check.py`` independently integrates
  the total magnetic field (before squaring) over the gap and lower
  ball, with radial and harmonic controls on the same trajectory.
  ``trace_currents.py`` compares fresh volume/sheet source moments with
  the radial representation and its Ampere flux derivative on that
  history, including its nonzero rates.
  ``trace_projection_check.py`` isolates potential-projection quadrature
  and can independently integrate the lower free-potential normal field.
  ``trace_potential_tail.py`` bounds its omitted energy using the exact
  scalar/gradient norms, checking the saved amplitudes and a weakly
  represented trial direction without increasing the magnetic cutoff.
  Its optional ``--surface-energy`` controls compare independent
  surface-integral energy forms. These test quadrature, not a new
  trajectory. The gradient and unsubtracted scalar product rules fail
  on an unresolved regional direction; see the main validation note.
  ``steady_source_check.py`` holds the current steady coefficients
  fixed and compares interpolated with freshly integrated lower
  electric curls, isolating source error from potential-space error.
  ``trace_energy_band.py`` integrates disjoint harmonic energy bands
  for the unchanged physical trial. ``refine_energy.py`` adds those
  complete forms and re-solves with unchanged boundary work. Every
  potential/current cross term and the lower ball are included; bands
  add by orthogonality, not by a diagonal stabilization. Diagnostic
  current reconstruction contracts each saved band before combining
  it in the correct cosine/sine ordering, bounding memory use.
  ``refine_radial_energy.py`` uses the saved CF current moments as
  radial-current derivative data. It updates the exact toroidal energy
  difference and re-solves without additional source integration or
  new physical coordinates. Its recorded representation is used by
  every subsequent field reader, not just the current diagnostic.
  ``trace_checks.py --weak-only`` tests harmonic Faraday moments by
  integration by parts, including interface distributions; it does not
  repeat the local or ribbon probes.
  It separates the instantaneous steady-curl contribution from the
  dynamic remainder, retaining their cross term and the unmodified
  total residual. ``trace_interfaces.py`` checks both lower footprints
  and the upper grazing curve using the actual saved steady/dynamic
  trial and geometry, including all FAC, sheet and drive contributions.
  These paths do not by themselves establish full model acceptance.
  ``trace_checks.py --steady-potential-tests`` additionally reintegrates
  every retained free-potential work equation. The reported dual norm
  uses the symmetric work metric, so it is invariant under coordinate
  scaling. This distinguishes quadrature errors from unretained
  electric-curl errors; it does not test every FAC work equation.
* ``boundaries.py``, ``lower_normal.py``, ``lower_equation.py`` and
  ``ribbon_check.py`` check independent boundary equations, direct normal
  fields, unretained moments and complete endpoint induction.
* ``lower_interface.py`` and ``interface_control.py`` examine the lower
  footprints and upper grazing curve. ``lower_energy_control.py`` changes
  the energy integration on a fixed trajectory.

Latest completed checks
------------------------

``joint-native32-energy80-continuity.npz`` is the current re-solve,
SHA256 ``bfb50ae60d6f820d6c8969df609c1335c2a08d0d95182162b6a702a5b75d0afb``.
Its matching ``joint-energy80-continuity-{currents,full-energy,boundaries,weak}.json``
reports check currents, complete energy, boundary equations and ribbons
on that same trajectory. Current derivative defects improve substantially
without additional source samples; complete current-moment errors are
below 1.65e-5 at the two interior probes and 1.18e-4 at a held-out point
30.6 m below the upper sphere. Finite energy agrees within 7.2e-15.
Lower/upper weak Faraday remains 1.914%/0.712%, and worst local lower
Faraday remains 23.3%. Full acceptance is false. The unresolved pure-
potential tail counterexample is unchanged by this toroidal repair.

The subsequent ``joint-energy80-continuity-taylor-weak256.json`` tests
an independent scalar-difference surface-energy integral on the same
unresolved potential direction. At 256 longitudes, transverse orders
8/16 give omitted/retained energy estimates 27.774/26.938. This is
diagnostic progress, not a converged full energy assembly; no new
trajectory has been solved from it. The original gradient and raw
scalar product rules fail independent norm-bound checks and are not
used in the evolution.

``joint-energy80-continuity-steady-sources.json`` compares the prepared
and directly integrated lower source curls on the same steady state.
At the worst sampled point, the direct curl is 0.5974% of the local
electric-over-radius scale, while replacing the interpolant changes
it by only 0.04147% of that scale. Source interpolation alone is not
the steady-closure fix. This is not a dynamic Faraday normalization.
The new energy identities and existing contracts pass **211 targeted
tests**, recorded in ``surface-energy-tests.xml``. Full acceptance is
still false; the energy representation and steady closure both remain
open.

Reproduce these diagnostic checks with fresh destinations::

   audit_dir=docs/validation/igrf_interface_potential_audit_2026-10-14
   PYTHONPATH=.:src:../kompe/src OPENBLAS_NUM_THREADS=1 python "$audit_dir/trace_potential_tail.py" \
     --history "$audit_dir/joint-native32-energy80-continuity.npz" --orders 8 16 \
     --longitudes 256 --trial-direction-only --surface-energy taylor \
     --output /private/tmp/igrf-surface-energy.json
   PYTHONPATH=.:src:../kompe/src OPENBLAS_NUM_THREADS=1 python "$audit_dir/steady_source_check.py" \
     --history "$audit_dir/joint-native32-energy80-continuity.npz" --source-order 32 \
     --output /private/tmp/igrf-steady-sources.json

Reproduce the radial refinement and its checks with fresh destinations::

   audit_dir=docs/validation/igrf_interface_potential_audit_2026-10-14
   PYTHONPATH=.:src:../kompe/src OPENBLAS_NUM_THREADS=4 python "$audit_dir/refine_radial_energy.py" \
     --history "$audit_dir/joint-native32-energy80-panels.npz" \
     --output /private/tmp/igrf-continuity.json
   PYTHONPATH=.:src:../kompe/src OPENBLAS_NUM_THREADS=1 python "$audit_dir/trace_energy_check.py" \
     --history /private/tmp/igrf-continuity.npz --degrees 64 80 --orders 48 80 \
     --output /private/tmp/igrf-continuity-energy.json
   PYTHONPATH=.:src:../kompe/src OPENBLAS_NUM_THREADS=1 python "$audit_dir/trace_currents.py" \
     --history /private/tmp/igrf-continuity.npz --orders 64 96 --longitudes 224 \
     --bands 32 64 80 --fractions .45 .97 .99999 .9999996372685616 \
     --output /private/tmp/igrf-continuity-currents.json
   PYTHONPATH=.:src:../kompe/src OPENBLAS_NUM_THREADS=1 python "$audit_dir/trace_checks.py" \
     --history /private/tmp/igrf-continuity.npz --degrees 64 80 --ribbon-order 48 72 \
     --work-orders 32 48 --work-longitudes 192 --output /private/tmp/igrf-continuity-boundaries.json
   PYTHONPATH=.:src:../kompe/src OPENBLAS_NUM_THREADS=1 python "$audit_dir/trace_checks.py" \
     --history /private/tmp/igrf-continuity.npz --weak-only --degrees 80 \
     --work-orders 80 96 --work-longitudes 224 --output /private/tmp/igrf-continuity-weak.json

Earlier controls
-----------------

``joint-native32-energy80.npz`` is the complete energy-band re-solve,
SHA256 ``34b7d30fe403fc9fe219ddd9bf4832a388d791bceafa6e99e4734be22794e476``.
The matching ``joint-energy80-weak.json``, ``joint-energy80-boundaries.json``,
``joint-energy80-currents.json``, ``joint-energy80-full-energy.json`` and
``joint-energy80-potential-tail.json`` refer to that same trajectory.
Low-band weak Faraday improves, but full-band/local checks do not converge
uniformly; see the current validation page. This history predates the
new grazing source-quadrature fixes. It is not their acceptance test.

``joint-native32-steady-potential-tests.json`` rules out underintegration
of the retained potential equations as the explanation of the visible
steady curl. It does not test all FAC equations or prove completeness
of the trial space. The logarithmic endpoint and cancellation tests,
plus existing physical identities, pass **206 targeted tests**;
``grazing-energy-tests.xml`` records that run. The initial Hermite control
used inaccurate source moments and was not selected. Repeating it after
the source corrections improves the independent off-grid derivative
checks by four to five orders of magnitude. The subsequent continuity
re-solve and its separate physical checks are described in the current
validation page. The single-panel ordinary Gauss control failed the
constant-alpha dipole identity and is not the selected source rule.

The completed ``joint-energy-band81-96`` preparation still uses the old
source rule. Do not treat it as corrected-source convergence evidence.
Corrected preparations have the explicit ``-panels`` suffix; their
source data and code provenance are recorded separately.

``joint-native32-potential-tail.json`` checks radial quadrature orders
32/48 on the unchanged current trajectory. It finds an allowed lower
potential combination whose omitted energy is at least **173,322 times**
the retained energy; the positive finite-cutoff Gram matrix is not a
uniformly accurate physical norm. On the actual saved rates, this
component's omitted field norm is at most **0.414%** of the full retained
rate-field norm. The worst-case weakness and actual solution error are
different questions. Neither statement bounds total error including FAC
cross terms or local boundary derivatives. See the main validation page
for the derivation and qualifications. No state or load was changed.

``joint-native32-potential-tail-refined.json`` is the independent
longitude-refinement control, using order 48 and 256 longitudes.
The estimates change by less than 3e-12 relative. The earlier targeted
verification was **194 tests passed**, including independent volume
tests of the new bounds; report ``potential-tail-tests.xml``.
Ruff and the strict Sphinx build pass. These are not full model acceptance.
Reproduce with a fresh destination::

   audit_dir=docs/validation/igrf_interface_potential_audit_2026-10-14
   PYTHONPATH=.:src:../kompe/src OPENBLAS_NUM_THREADS=1 python "$audit_dir/trace_potential_tail.py" \
     --history "$audit_dir/joint-native32-energy64.npz" --orders 32 48 \
     --longitudes 256 --output /private/tmp/igrf-potential-tail.json

``joint-native32-energy64.npz`` is a new source-conforming re-solve,
SHA256
``e3ed7d16501a757ff6e5115131f2ca8d510223030725455d8ecc5e6d551c94fb``.
It retains every FAC and both sheets, adds 82 closed FAC coordinates
and 464 native lower potentials, and evolves from its own steady state.
Its boundary/ribbon, weak Faraday, current, energy and interface reports
are respectively ``joint-native32-checks.json``,
``joint-native32-weak.json``, ``joint-native32-current-checks.json``,
``joint-native32-energy-checks.json`` and ``joint-native32-interfaces.json``.
Each refers to that exact trajectory. None claims full acceptance.

The new lower weak Faraday norm is 1.421%, versus 1.753% previously;
the worst closed ribbon mismatch is 6.12%, versus 10.71%. Worst sampled
lower/upper normal Faraday remains 9.06%/1.36%, and some probes worsen.
The steady ring tests also show nonuniform improvement. Thus the
refinement is **not a completed boundary-closure fix**. See the main
validation page for normalizations, independent current/energy results
and the distinction between numerical rank and physical resolution.

``joint-native32-energy-rate-checks.json`` additionally integrates the
squared magnetic-rate norm, separately from the energy derivative.
The measured degree-49--64 band is up to **4.90% in rate-field norm**
(0.240% in its square); it is not a bound on the omitted tail.
``joint-native32-direct-normal.json`` directly integrates the lower
free-potential normal rate. On the unchanged trajectory it exposes
Faraday errors up to 18.67%, with order-12-to-20 changes below 1.36e-5
of the rate norm. Correcting only final field evaluation is not enough.

``joint-native32-interface-refined.json`` checks source orders 32/48/64
at the same history, approaching the lower footprints to 9--11 m.
The closest lower difference is at most 2.28e-5 of the electric norm,
with a comparable 1.98e-5 quadrature change: the limit is unresolved.
Upper differences decrease under approach, reaching 0.0224% at 23 km
separation. No finite missing interface jump is established, and no
new physical interface law is added.

Reproduce the new potential refinement and trajectory using the saved
joint-current steady solve and hash-checked source integrals::

   audit_dir=docs/validation/igrf_interface_potential_audit_2026-10-14
   PYTHONPATH=.:src:../kompe/src OPENBLAS_NUM_THREADS=1 python "$audit_dir/steady_native.py" \
     --steady "$audit_dir/steady-joint-closed-p5-m20.json" --degree 32 \
     --output /private/tmp/igrf-joint-native32.json
   PYTHONPATH=.:src:../kompe/src OPENBLAS_NUM_THREADS=1 python "$audit_dir/trace_energy.py" \
     --steady /private/tmp/igrf-joint-native32.json \
     --sources "$audit_dir/joint-current-p5-m20-l64.npz" \
     --degree 64 --upper-projection-order 64 \
     --output /private/tmp/igrf-joint-native32-energy64.json

Run ``trace_checks.py`` (both local/ribbon and ``--weak-only`` paths),
``trace_currents.py`` and ``trace_energy_check.py`` against that same new
NPZ, and ``trace_interfaces.py`` against its JSON. The saved reports
record all quadrature options. ``trace_energy.py --prepare --reuse-sources``
can reuse bitwise-identical current columns at identical geometry and
quadrature; the new preparation computed 82 columns and reused 441.

Verification for that earlier revision: **191 tests passed**, report
``joint-refinement-final-tests.xml``; Ruff check and format check passed.
These test exact embeddings, physical identities, unchanged current
columns and the independent magnetic-rate norm, not full acceptance of
the experimental model. The strict Sphinx build also passes.

``coordinated24-steady-transient-weak.json`` and
``coordinated24-source-interfaces.json`` both refer to the original
source-conforming history with hash
``a90b79cefaf989bb1a1e8afd195fa6155b5e0231bd8b7bae5403e7ce3a6f5443``.
Only 0.0562% of the dynamic-rate scale in the lower weak Faraday error
comes from the steady curl, against a 1.753% total. Improving steady
closure alone cannot fix the lower dynamics. Upper error has a larger
steady contribution. The upper interface differences decrease under
approach; the closest lower-footprint differences are small but not
source-quadrature-converged. See the main validation page for actual
separations, normalizations and uncertainty. No new interface condition
or accepted trajectory follows from these diagnostics.

Reproduce these fixed-history checks with fresh output paths::

   audit_dir=docs/validation/igrf_interface_potential_audit_2026-10-14
   PYTHONPATH=.:src:../kompe/src OPENBLAS_NUM_THREADS=1 python "$audit_dir/trace_checks.py" \
     --history "$audit_dir/coordinated24-energy64-projection64.npz" \
     --degrees 64 --weak-only --work-orders 80 \
     --output /private/tmp/igrf-steady-transient-weak.json
   PYTHONPATH=.:src:../kompe/src OPENBLAS_NUM_THREADS=1 python "$audit_dir/trace_interfaces.py" \
     --solution "$audit_dir/coordinated24-energy64-projection64.json" \
     --orders 24 32 --output /private/tmp/igrf-source-interfaces.json

The preceding truncated-load control is **rejected**, not an accepted model.
``matched-boundary-summary.json`` verifies that its boundary, current,
weak and energy reports all refer to ``coordinated24-matched64.npz``,
SHA256
``b1a96f77186c8e8c22341a42565dd66e64984abfbec3ed5ab62e3b1802c5b8af``.
``trace_loads.py`` deliberately reassembles both loads from the retained
magnetic field, retaining the same 3123 coordinates and physical laws,
then re-solves from its own steady state. It is a negative control,
not the default evolution path.

The matched complete-field energy agrees with its matrix to 8.2e-15,
but lower weak Faraday is 115.8%, compared with 1.753% for source traces.
Its 80/96 quadrature change is only 1.7e-7 of the dynamic-rate norm.
The cap ribbon mismatch reaches 87.6%. Upper high-band weak curls are
not quadrature-converged. Fresh current moments and their derivative
checks still pass at their stated finite cutoff; they do not establish
pointwise alignment with B0 or the distributional interface equations.

The main validation page gives the mathematical reason: truncated
current fields need not be force-free, so ideality no longer removes
their volume-work term from the weak induction equation. Do not change
the physical current representation just to match the energy cutoff.
The original source-trace boundary solve is retained. This experiment
does not establish convergence of the full physical model.

Verification for that earlier revision: **151 tests passed**, Ruff format/check
passed, and the strict Sphinx build passed. The test report is
``matched-boundary-final-tests.xml``. These are software and independent
identity checks, not substitutes for the failed physical diagnostics.

Reproduce this negative control and same-history checks with fresh
output paths::

   audit_dir=docs/validation/igrf_interface_potential_audit_2026-10-14
   PYTHONPATH=.:src:../kompe/src OPENBLAS_NUM_THREADS=1 python "$audit_dir/trace_loads.py" \
     --history "$audit_dir/coordinated24-energy64-projection64.npz" \
     --output /private/tmp/igrf-matched-loads.json
   PYTHONPATH=.:src:../kompe/src OPENBLAS_NUM_THREADS=1 python "$audit_dir/trace_checks.py" \
     --history /private/tmp/igrf-matched-loads.npz --degrees 64 \
     --ribbon-order 48 72 --work-orders 80 96 \
     --output /private/tmp/igrf-matched-loads-checks.json
   PYTHONPATH=.:src:../kompe/src OPENBLAS_NUM_THREADS=1 python "$audit_dir/trace_checks.py" \
     --history /private/tmp/igrf-matched-loads.npz --degrees 64 --weak-only \
     --work-orders 80 96 --output /private/tmp/igrf-matched-loads-weak.json
   PYTHONPATH=.:src:../kompe/src OPENBLAS_NUM_THREADS=1 python "$audit_dir/trace_energy_check.py" \
     --history /private/tmp/igrf-matched-loads.npz --degrees 48 64 --orders 32 64 \
     --output /private/tmp/igrf-matched-loads-energy.json
   PYTHONPATH=.:src:../kompe/src OPENBLAS_NUM_THREADS=1 python "$audit_dir/trace_currents.py" \
     --history /private/tmp/igrf-matched-loads.npz \
     --output /private/tmp/igrf-matched-loads-currents.json

The corrected-geometry, jointly refined dynamic history is now
``coordinated24-energy64-projection64.npz``, with SHA256
``a90b79cefaf989bb1a1e8afd195fa6155b5e0231bd8b7bae5403e7ce3a6f5443``.
It uses the final ``steady-lower24-closed20-cap-p5-m3`` trial and the
shared-current preparation ``regular-current-p5-m20-l64.npz``.
The older ``coordinated24-energy64.npz`` is superseded: its upper
potential projection was underintegrated. ``trace_projection_check.py``
isolates that error on a fixed history; the new history actually
reassembles energy and re-solves after correcting the projection.
The lower projection, current sources and physical boundary laws are
unchanged. ``coordinated24-corrected64-energy-checks.json`` independently
integrates the full magnetic energy, and
``coordinated24-corrected64-current-checks.json`` checks fresh current
moments on this same trajectory. Boundary/ribbon and re-solve controls
must be read with that exact history; older checks below do not validate
it. Full-model acceptance remains false.

``coordinated24-energy48-projection64.npz`` is a separate re-solve at
magnetic cutoff 48, SHA256
``830b805c4254a60a9e5b4dd8f3884738e40f3fe213a4fec844bc0d599334690f``.
It retains exactly the same potential/current coordinates and load.
In the degree-64 energy norm, saved states differ by at most 0.0407%,
and nonzero rates by at most 1.24%. This is not a bound on local fields
or the remaining harmonic tail. No singular values, coordinates or
physical interface terms were removed.

The matching ``coordinated24-corrected64-checks.json`` reports maximum
sampled upper/lower normal Faraday errors of 1.34%/9.79%, and a closed
ribbon error of 10.71%. Ribbon order 48 to 72 does not remove it.
``coordinated24-corrected64-weak-refined.json`` resolves the harmonic
test integrals separately: degree-1--64 lower/upper residual norms are
1.753%/0.591%. Native lower degrees through 24 pass to 1.20e-8; most
remaining lower error power lies in degrees 49--64.
``coordinated24-corrected64-normal-checks.json`` replaces only the free
lower-potential normal rate by converged direct sheet integration.
It exposes defects up to 18.09%, rather than curing them. This is a
fixed-history negative control, not a re-solve or energy acceptance.
The unresolved issue is joint evolution/reconstruction accuracy, not
merely the final field evaluator. See the main validation page for
normalizations and limitations.

With the prepared, hash-checked inputs above, reproduce the corrected
solve and its checks with fresh output paths::

   audit_dir=docs/validation/igrf_interface_potential_audit_2026-10-14
   PYTHONPATH=.:src:../kompe/src OPENBLAS_NUM_THREADS=1 python "$audit_dir/trace_energy.py" \
     --steady "$audit_dir/steady-lower24-closed20-cap-p5-m3.json" \
     --sources "$audit_dir/regular-current-p5-m20-l64.npz" \
     --degree 64 --upper-projection-order 64 \
     --lower-traces "$audit_dir/coordinated24-energy64.npz" \
     --output /private/tmp/igrf-projection-fixed.json
   PYTHONPATH=.:src:../kompe/src OPENBLAS_NUM_THREADS=1 python "$audit_dir/trace_checks.py" \
     --history /private/tmp/igrf-projection-fixed.npz --ribbon-order 24 48 72 \
     --output /private/tmp/igrf-projection-fixed-checks.json
   PYTHONPATH=.:src:../kompe/src OPENBLAS_NUM_THREADS=1 python "$audit_dir/trace_checks.py" \
     --history /private/tmp/igrf-projection-fixed.npz --degrees 64 --weak-only \
     --work-orders 64 80 --output /private/tmp/igrf-projection-fixed-weak.json
   PYTHONPATH=.:src:../kompe/src OPENBLAS_NUM_THREADS=1 python "$audit_dir/trace_projection_check.py" \
     --history /private/tmp/igrf-projection-fixed.npz \
     --checks /private/tmp/igrf-projection-fixed-checks.json --orders \
     --normal-orders 12 20 --output /private/tmp/igrf-projection-fixed-normal.json

The reused lower traces have been independently checked by projection
orders 48/64; omitting ``--lower-traces`` recomputes them. To repeat the
degree-48 comparison, change ``--degree`` and the output path, keeping
upper projection order 64 and the identical steady trial. Full energy
and current checks are separate commands with ``trace_energy_check.py``
and ``trace_currents.py``, each taking the same ``--history`` and a fresh
``--output``. Final targeted tests: 140 passed. No production NumPy/JAX
simulation behavior is changed by these CPU audit controls.

``lower-native24-summary.json`` joins all completed checks of
``lower-native24-work32.npz`` after verifying their history hashes.
The trajectory SHA256 is
``27c2a350226d454581cb4d78b332538d94f65c7689eba607c44f8cb1a9761bd1``.
Native lower degree 24 improves the closed direct errors to 2.055% and
5.241%, while the cap remains 8.989%. SH1--48 gives 1.710%; endpoint
induction still reaches 1.709%. Independent current continuity includes
volume FAC and sheet endpoints for both state and ODE rate: 4.47e-6 and
2.53e-5 in SH1--48. The finite-area current and complete energy checks
use the identical history. These are not full model acceptance.

The same-space lower work control reproduces the old matrix's free rows
to 2.93e-15, then refines all pairings from 16x128 to 32x192, split at
the same spline knots. State/rate changes are only 3.44e-8/3.92e-7 in
energy norm. Raw harmonic subtraction precedes QR normalization;
expanding large cancelling terms separately needlessly loses accuracy.
The diagnostic regional weak residual nevertheless grows on a finer
rule, so its integration cannot yet be called converged.

``geometry-regular.json`` and ``geometry-regular-fine.json`` identify
and test an actual defect: the old cap chart folds near its lower
footprint, and its polar endpoint is a small ring instead of one point.
The corrected Hermite interpolant preserves traced nodes, the exact
separator chain rule and polar collapse. It removes the sampled folds
without a coordinate shift or smoothing. Moderate 20/40 to 24/56
angular/longitude refinement improves independent trace/alignment checks.
The earlier ``geometry-separator.json`` is the intermediate control
before polar collapse and tracing accuracy were corrected.

The new geometry arrays are separate from the old geometry file.
**No dynamic history has yet been reassembled with them.** Both
boundary-source tables and work forms have now been rebuilt for the
steady control below. Old volume-energy integrals must not be combined
with the new chart and described as a consistent full dynamic solve.

The nested current-space controls are in
``lower-native24-current-space*.json``. Reducing the radial FAC degree
to one substantially worsens cap endpoint induction; degree two
improves it but is not uniformly better than degree three. This is a
controlled trial-space comparison, not a reason to filter current modes.

Preceding evidence
-------------------

The preceding broad result is joined in ``broad-gradient-summary.json``.
Its direct lower errors remain 9.07%, 4.17%, 8.41%; its successful
finite-area current and algebraic-energy checks are not substitutes for
the failed electric equations. The upper controls are recorded in
``upper-projection-control-q64.json``, ``upper-projection-control-q96.json``
and the ``upper-gradient-*`` re-solve/check reports.

``upper-projection-summary.json`` joins the preceding, independently
re-solved trajectory after verifying every report's history hash.
Rule 64x160 versus 96x256 gives state/rate energy-norm differences
6.52e-14/1.73e-12, without changing the physical space or loads.
The finer trajectory still has direct lower defects 9.0716%, 4.1673%,
8.4127% and an SH17--48 defect of 2.28613%, confirmed on two work rules.
Endpoint induction, finite-area currents, both interface limits and
energy were checked on that same finer trajectory. Current errors stay
below 3.09e-6/2.64e-5 for state/rate; the algebraic energy defect is below
4.82e-16. The fixed-history energy cutoff increments remain about 0.44%
and 0.45%, not omitted-tail bounds. Cutoff 32 has 25 unresolved energy
coordinates and is unsuitable for evolution.

The new residual distribution separates geographic degree/order and
physical distance to the actual traced curves. In the measured band,
about 54% of the steady squared defect lies within 5 degrees of the
footprints, versus 1% near the magnetic equator. Nonzero-time fractions
are 24% and 1.5%. These are not pointwise error bounds, nor estimates
of the missing harmonic tail. They focus the remaining investigation
on compatible footprint response and its spatial/energy representation.

The projection control compares the same physical potential by scalar
and gradient integration on independently refined rules. The upper
worst-combination physical gradient norm converges to 1.0684128503.
The two methods agree on the finer rule; the preceding stored
coefficients differ by about 12.1% in gradient norm for that particular
combination. This is a basis diagnostic, **not a 12.1% trajectory error**.

Removed/rejected paths
----------------------

``paired_potentials.py`` is a rejected numerical control, not a selected
representation. Its twenty rotated cap-current shapes nearly duplicate
the existing lower potential space and amplify small source errors.
``steady-cap-p5-paired.json`` and its ring report retain that negative
evidence. Do not use this trial for evolution; ``trace_energy.py`` rejects
it explicitly. Reusing a scalar basis is mathematically possible, but
adding independently interpolated gradient components is not a
structure-preserving implementation of that idea.

``boundary_coordinates.py`` no longer accepts ``--lower-work`` matrices
formed by mixing direct and truncated-source pairings. The failed
experiment is retained under ``rejected/lower_work.py`` solely for
reproducibility. The region-only upper trial that lacked the exact
physical SH subspace has also been removed from ``coupled.py``; the
current path always retains SH plus interface shapes. The upper-interface
check now requires an explicit history instead of silently selecting an
old experiment. No result files or trajectory evidence were deleted.
Old scalar-projection caches are rejected explicitly. All audit time
integration uses the shared scaled-energy rank check; positive roundoff
is not accepted as a resolved magnetic degree of freedom.

Reproduce a projection control and coupled re-solve
----------------------------------------------------

With the prepared local data available, choose a fresh output path::

   audit_dir=docs/validation/igrf_interface_potential_audit_2026-10-14
   OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
   PYTHONPATH=.:src:../kompe/src python "$audit_dir/projection_control.py" \
     --history "$audit_dir/local-coupled-n4-gradient-s16-l48.npz" \
     --boundary upper --order 96 --longitudes 256 \
     --output /private/tmp/igrf-upper-projection-control.json

   OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
   PYTHONPATH=.:src:../kompe/src python "$audit_dir/upper_projection.py" \
     --history "$audit_dir/local-coupled-n4-gradient-s16-l48.npz" \
     --order 96 --longitudes 256 \
     --output /private/tmp/igrf-upper-projection-solve.json

Reports record exact trajectory/source hashes. Large NPZ files are local
audit preparations, not a self-contained fresh-clone dataset. The
preceding preparation commands and scope restrictions remain in
``HISTORY.rst``. Do not confuse the ``lower-direct-q24.npz`` sample-grid
name with Green integration order: that table used source order 16.

Verification
-------------

The coordinated-refinement checks are in
``coordinated-refinement-tests.xml`` (141 passed). The subsequent exact
geometry contraction reuse, bounded-memory shell integration and trace
energy identities are checked in ``coordinated-energy-tests.xml``
(79 passed, with two existing JUnit property warnings). The expanded
repeated-coordinate finite-difference Jacobian test also passes.
Ruff formatting/checks and a strict Sphinx build pass. These CPU audit
changes do not imply a new production NumPy/JAX workflow validation.

167 current targeted NumPy tests pass in ``geometry-regular-tests.xml``.
These include the corrected geometry, nonuniform IGRF current
reconstruction, lower-work pairings and distributional current
continuity. The original analytic tolerances are retained. Two pytest
warnings concern JUnit's handling of recorded numerical properties.

Previously, 410 targeted NumPy tests passed in ``upper-projection-tests.xml``, followed
by the added manufactured localization/zero-residual regression. The 93
portable field-line, magnetic-energy and impedance tests passed on JAX.
The changes in this round are CPU audit paths. These tests
verify numerical/physical contracts; they do not certify the failed
full IGRF boundary reconstruction.

Reproduce the corrected geometry control
-----------------------------------------

Use a fresh output filename; existing evidence is not overwritten::

   PYTHONPATH=.:src:../kompe/src OPENBLAS_NUM_THREADS=1 \
     VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
     python docs/validation/igrf_interface_potential_audit_2026-10-14/geometry_control.py \
     --previous docs/validation/igrf_trace_audit_2026-10-13/geometry.npz \
     --degree 24 --longitudes 56 --output /private/tmp/igrf-geometry-control.json

The output NPZ is a new reusable geometry preparation, **not** a new
history. The old file is read only for the explicit comparison.

Steady boundary isolation
-------------------------

``steady-geometry-reference.json`` reproduces the preceding steady
solution to 6.18e-12 in boundary-work norm. The independently checked
endpoint defects remain 0.64454% on the closed line and 0.25336% on the
cap. Source orders 16 and 24 agree. At steady state the equations are
``D x = -f``; neither volume magnetic energy nor a time integrator can
explain this mismatch. This is not a dynamic or energy validation.

``steady-geometry-regular.json`` is the completed corrected-geometry
re-solve. The closed/cap endpoint defects are 0.64319%/0.25347%,
confirmed at source orders 16 and 24. The geometry correction fixes
the chart defect but is not the main cause of this steady mismatch.
The new reusable source tables are ``regular-lower-q24.npz`` and
``regular-upper-q24.npz``; their JSON reports identify the common
``geometry-regular-fine.npz`` preparation.

``steady-closed-p3-p5.json`` isolates two additional closed FAC degrees
on that geometry. Three closed and two cap probes show essentially no
improvement. The worst closed errors are 1.1202%, 1.1211%, 1.1216%;
the worst cap error remains 0.90285%. This rejects closed radial
enrichment as the principal remedy; the extra coordinates are not a
new default or a dynamic model change. ``regular-closed-p5.npz`` is
the reusable source preparation for this explicit control.

``steady-lower-n8.json`` doubles only the lower regional potential's
radial intervals from four to eight. The closed/cap endpoint defects
remain 0.64179%/0.25343%, despite some local curl improvement.
``steady-lower-n8-longitude.json`` locates most near-footprint curl
power above the retained apex-longitude order 12.

``steady-lower-m16.json`` retains four radial intervals and increases
only the lower potential longitude order to 16. It adds 240 coordinates
instead of 400. Direct-source order-24 closed curls, scaled by |E|/r,
fall from 0.35267%/0.21619% to 0.01578%/0.04177%; cap lower curl falls
from 0.02694% to 0.00322%. The closed/cap mapping defects nevertheless
remain 0.65190%/0.25336%.

``steady-lower-m16-mapping-spectrum.json`` then finds 99.48%, 99.65%
and 99.77% of the closed mapping-covector error power above the FAC
cutoff of 12 on the three tested rings. These Fourier indices belong
to the geographic apex chart, not magnetic longitude or geographic SH.
The ring spectra use source interpolation and no area weighting;
direct source integration remains the separate check of probe errors.
This separates the two restrictions rather than treating a smaller
curl as proof of correct endpoint mapping.

``steady-closed-m12-m16.json`` refines only closed FAC longitude from
12 to 14 to 16, retaining the order-16 lower potential. Maximum direct
closed endpoint errors are 1.1328%, 0.4467%, 0.3035%. The final state
hash is ``ab2abe67e951f460b67708d5a9a3612cd43ab3bde9738360ba69be58825dd9d1``.
``steady-closed-m16-mapping-spectrum.json`` checks that exact state:
closed ring mapping RMS drops from 0.8969%/1.8161%/2.1299% to
0.2221%/0.4645%/0.8596%. The remaining power is mainly above order 16.

This adds only 32 current coordinates, but is not yet a balanced
refinement: a direct near-footprint curl increases to 1.1919%, and
cap mapping still reaches 0.8795%. Individual point errors are not
all monotone. The unchanged potential and cap/upper spaces remain
limitations; no dynamic or energy acceptance is inferred.

``steady-closed-m16-full-spectrum.json`` extends that diagnostic to
both cap legs at angles 0.15 and 0.4. Unlike the closed mismatch,
91.8--99.5% of cap covector-error power lies within orders 0--12,
primarily 0--2. The cap ring RMS is 0.40--1.01%. More longitude modes
everywhere are therefore not a demonstrated general remedy.

``steady-lower20-closed-m12-m16.json`` is the completed balanced
follow-up. It retains four radial intervals and increases only lower
potential order to 20. Direct maximum closed mapping errors at FAC
orders 12/14/16 are 1.1364%/0.4447%/0.3015%. At FAC order 16 the
largest of the six direct closed curl checks falls from 1.1919% to
0.1380% when potential order increases 16 to 20. The full steady state
hash is ``5c97c2eb12121dc6105c8faa56659a2026d2b987b2613d3694bedcd36e5d402f``.
``steady-lower20-closed16-spectrum.json`` checks this exact state:
closed ring mapping RMS is 0.2225%/0.4691%/0.8594%, and near-footprint
curl RMS falls from 1.2943%/1.1292% to 0.4696%/0.3194%. Cap mapping
is essentially unchanged. These are steady spatial controls, not
replacements for the missing dynamic/current/interface/energy audit.

Both loads must use the same new geometry. ``prepare_work.py`` now
requires an explicit ``--geometry``; the steady driver checks each
table's geometry and content hashes. Use fresh output paths::

   audit_dir=docs/validation/igrf_interface_potential_audit_2026-10-14
   PYTHONPATH=.:src:../kompe/src OPENBLAS_NUM_THREADS=1 python "$audit_dir/prepare_work.py" \
     --geometry "$audit_dir/geometry-regular-fine.npz" --boundary inner \
     --order 24 --longitudes 64 --source-order 16 --representation boundary-current \
     --output /private/tmp/igrf-steady-lower.npz
   PYTHONPATH=.:src:../kompe/src OPENBLAS_NUM_THREADS=1 python "$audit_dir/prepare_work.py" \
     --geometry "$audit_dir/geometry-regular-fine.npz" --boundary upper \
     --order 24 --longitudes 64 --source-order 16 --representation boundary-current \
     --output /private/tmp/igrf-steady-upper.npz
   PYTHONPATH=.:src:../kompe/src OPENBLAS_NUM_THREADS=1 python "$audit_dir/steady_geometry.py" \
     --reference "$audit_dir/lower-native24-upper96.npz" \
     --harmonics "$audit_dir/lower-native24-gradient.harmonics.npz" \
     --geometry "$audit_dir/geometry-regular-fine.npz" \
     --lower /private/tmp/igrf-steady-lower.npz --upper /private/tmp/igrf-steady-upper.npz \
     --output /private/tmp/igrf-steady-solve.json

The previous QR coordinates and retained-SH subtraction are invertible
changes inside the complete retained potential space. Their reuse is
not reuse of old source/work integrals or the old energy matrix.
The new steady curl is scaled by ``|E|/r``, not by a zero magnetic rate.

For the angular control, first run the steady driver with
``--lower-longitude-degree 16`` and a fresh output path. Then::

   PYTHONPATH=.:src:../kompe/src OPENBLAS_NUM_THREADS=1 python "$audit_dir/closed_current_space.py" \
     --geometry "$audit_dir/geometry-regular-fine.npz" \
     --sources /private/tmp/igrf-closed-m16.npz --degree 3 --longitude-degree 16 --prepare
   PYTHONPATH=.:src:../kompe/src OPENBLAS_NUM_THREADS=1 python "$audit_dir/closed_current_space.py" \
     --geometry "$audit_dir/geometry-regular-fine.npz" \
     --sources /private/tmp/igrf-closed-m16.npz --degree 3 --longitude-degree 16 \
     --steady "$audit_dir/steady-lower-m16.json" --output /private/tmp/igrf-closed-m16.json
   PYTHONPATH=.:src:../kompe/src OPENBLAS_NUM_THREADS=1 python "$audit_dir/steady_longitude.py" \
     --steady /private/tmp/igrf-closed-m16.json --output /private/tmp/igrf-closed-spectrum.json

The final NPZ retains the actual potential coordinates and all nested
steady states. The diagnostic includes the added currents explicitly;
it must not evaluate the new state with only the old p3/m12 source map.
To reproduce the balanced follow-up, use
``--lower-longitude-degree 20`` in the first step, pass its new report
to the closed-current control, and reuse the prepared m16 currents.

Bounded cap-current refinement
--------------------------------

``regular-cap-p5-m2.npz`` prepares bounded degrees four and five at
longitude orders zero through two. The zero-residue differences retain
pole regularity. Removing their mean with the existing constant-alpha
mode is an invertible change inside the complete globally balanced
current space, not an additional per-cap current constraint.

``steady-cap-p3-p5.json`` re-solves with zero, ten and twenty additional
coordinates. Maximum direct cap mapping errors are
**0.9309%, 0.2074%, 0.1823%**. Its final state hash is
``aa3c4912d835cdfb928ac1d654de6b70a6eeffe22dbde82dc34ef2a16b839efe``.
``steady-cap-p5-spectrum.json`` checks that same state: the four cap
ring mapping RMS values change from 0.9279%/1.0145%/0.5734%/0.3950%
to **0.3506%/0.1795%/0.1666%/0.04534%**. Individual probes are not
monotone; the maximum closed direct curl increases from 0.1380% to
0.2103%. Remaining cap errors include omitted angular modes and radial
freedom at order three, which this targeted control did not enlarge.
No dynamic or full-energy acceptance follows.

``steady-cap-p5-direct32.json`` independently re-evaluates the final
state with direct source order 32, confirming the same state hash.
Cap endpoint error ratios differ from order 24 by at most 2.49e-10.
The largest closed curl-ratio change is 2.79e-5, not zero. Off-interface
boundary current continuity, comparing spatial derivatives with the
transported FAC amplitudes times the independently evaluated background
field, has maximum defect 1.28e-6 relative to load magnitude over radius.
This does not supply the still-missing volume/interface/dynamic checks.

With the prepared parent data available, use fresh outputs::

   audit_dir=docs/validation/igrf_interface_potential_audit_2026-10-14
   PYTHONPATH=.:src:../kompe/src OPENBLAS_NUM_THREADS=1 python "$audit_dir/cap_current_space.py" \
     --steady "$audit_dir/steady-lower20-closed-m12-m16.json" \
     --sources /private/tmp/igrf-cap-p5-m2.npz --prepare
   PYTHONPATH=.:src:../kompe/src OPENBLAS_NUM_THREADS=1 python "$audit_dir/cap_current_space.py" \
     --steady "$audit_dir/steady-lower20-closed-m12-m16.json" \
     --sources /private/tmp/igrf-cap-p5-m2.npz --output /private/tmp/igrf-cap-p5.json
   PYTHONPATH=.:src:../kompe/src OPENBLAS_NUM_THREADS=1 python "$audit_dir/steady_longitude.py" \
     --steady /private/tmp/igrf-cap-p5.json --output /private/tmp/igrf-cap-spectrum.json
   PYTHONPATH=.:src:../kompe/src OPENBLAS_NUM_THREADS=1 python "$audit_dir/cap_current_space.py" \
     --steady /private/tmp/igrf-cap-p5.json --sources /private/tmp/igrf-cap-p5-m2.npz \
     --verify --probe-order 32 --output /private/tmp/igrf-cap-direct32.json

The focused boundary/source suite now passes **100 tests** in
``cap-current-final-tests.xml``. These include independent dipole
current continuity of the new cap profiles at both boundaries and on
both legs, exact grazing-residue preservation, and completeness of
the enlarged balanced current space. These are CPU audit tests, not
a rerun of the full NumPy/JAX simulation suites.
