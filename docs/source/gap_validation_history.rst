Curved-gap validation history
==============================

This is the chronological numerical development record, including failed,
stopped and superseded trials. For the current equations, assumptions,
candidate and acceptance gates, see :doc:`gap_validation`. A passing
measurement below has only its stated candidate and refinement scope.

Fixed-width footprint evidence before the all-time extension
-------------------------------------------------------------

The :ref:`fixed-width audit <gap-fixed-width-footprint-check>` gives the
following final-time ratios for the finer saved history. S here is the
larger norm of its separately reported normal-rate and curl terms. These
are retrospective measurements, not a pass for all times or all of G3.

.. list-table:: Total-field footprint evidence
   :header-rows: 1

   * - Latitude half-width
     - Reference residual / S
     - Response residual / S
     - Normal-projection quadrature change / S, reference / response
   * - 2 degrees
     - 1.54e-8
     - 1.40e-9
     - 2.45e-10 / 3.53e-10
   * - 5 degrees
     - 2.07e-9
     - 1.61e-10
     - 4.00e-11 / 5.77e-11

The residual uses normal degree 6144, projection order 8192 and electric
order 1024. The quadrature change compares projection orders 4096 and
8192 at fixed normal degree 3072 and electric order 512. It does not
pretend to be an exact uncertainty bound for the finer result.

Thus the reported 26--36% sensitivity relative to a tiny response residual
is not evidence of a comparable error in the physical field, nor a reason
to demand more digits in that residual. The higher priorities are completing
G2--G3 across the fixed measurements and times, followed by G4--G6. The
:ref:`all-time extension <gap-footprint-history-check>` now finds a startup
failure in the cap-48 pilot that this final-time table could not detect.
The nonmonotonic footprint jumps and untested volume/upper-boundary behavior
must still be assessed; these fourteen moments cannot certify them.

.. _gap-fixed-assembly-controls:

Fixed-space assembly controls (2026-10-01)
------------------------------------------

The following re-solves hold all 11402 state coordinates fixed:
degree-192 caps, closed base degree 768 plus ten independent endpoint
profiles projected through degree 4096, and longitude orders 0--3.
Inputs, current space/tables, radial integration, upper potential and
physical loads are unchanged. Independently refine the lower-potential
energy quadrature and lower-boundary work quadrature. These are controls
on two approximations, not refinement of the entire magnetic field.

Both totals and their difference are retained. For the total response,
the maximum time-averaged footprint electric jump is:

.. list-table:: Independent assembly controls, same spatial probes
   :header-rows: 1

   * - Energy order
     - Lower-work order
     - 1 ms mean jump (V/m)
     - 10 ms mean jump (V/m)
   * - 6144
     - 5120
     - 3.62092e-7
     - 3.68493e-8
   * - 7680
     - 5120
     - 3.32485e-7
     - 3.40583e-8
   * - 9216
     - 5120
     - 3.18288e-7
     - 3.25311e-8
   * - 6144
     - 6400
     - 3.61970e-7
     - 3.65885e-8
   * - 6144
     - 7680
     - 3.61133e-7
     - 3.59155e-8

The final energy increment changes the 1 ms maximum by 1.41970e-8 V/m;
the final work increment changes it by 8.36514e-10 V/m. Work increments
are not monotone. These dimensional sensitivities do not establish a
zero limiting jump or substitute for frozen acceptance scales.
Reference mean-jump maxima remain below 6.33e-9 V/m. The startup step
and initial zero magnetic change are retained, without a ramp.

More importantly, a fixed seed at theta=58.9089934274, phi=153 degrees
retains a 1 ms mean normal-Faraday residual of approximately
6.8e-14 T/s in **every** one of these re-solves. Its two physical sides
are approximately +1.5746e-11 and -1.5678e-11 T/s: the mismatch is about
0.43% locally. The work-order sequence is 6.84651e-14, 6.79702e-14 and
6.84873e-14 T/s. Thus neither of these assembly refinements removes
this defect. This local ratio is explanatory, not a retrospective
replacement for the contract's fixed normalization.

At energy order 7680, the unchanged 36 seed probes and all 18 endpoint
normal equations were checked. The 1 ms response maxima are 6.86192e-14
and 2.01674e-14 T/s, respectively. The other new comparisons focus on
four existing seeds at +0.02 degrees from their original centres; the
failing point above belongs to that fixed set. No probes were moved
with resolution, but this focused subset does not cover the full gate.

On the order-9216 candidate, tightening Newton tolerance through
1e-8/1e-9/1e-10 changes the four response seed residuals by at most
2.61980e-16 and 5.23611e-18 T/s at 1 ms. Independently halving the
curl-difference spacing through 2.5e-5/1.25e-5/6.25e-6 radians changes
them by at most 8.48835e-18 and 2.88343e-17 T/s. The latter increments
are not monotone. Their conservative measured sensitivity sum is
2.90815e-16 T/s, far below the persistent defect. This checks those
diagnostic controls, not the unvaried current-field reconstruction.
The total reference is stationary in the exact held-input problem;
its tiny computed rates are reported in absolute units, not interpreted
through percentages of numerical equilibrium residue.

The original dense order-9216 attempt exited with code 137 and produced
no completed result. Kernel rows are now contracted in bounded blocks,
without changing the quadrature, diagonal singular integral or state.
The retry completed. A same-order check on four actual native startup
fields agrees with the old order-6144 dense metric to 8.01e-14 in the
normalized Gram. Independent harmonic-energy identities and uneven-block
tests also pass. This is a memory improvement, not physical smoothing.

``check_mage_resolution.py --reuse-assembly`` now isolates either
quadrature and preserves cached continuations and incoming forcing.
Fresh-versus-reused physical assemblies and startup histories agree in
the regression test. The native runs above predate the last preservation
change: energy runs retain bit-identical work and forcing; their
recomputed Pu differs by at most 1.63e-19. Work runs retain bit-identical
H, while recomputed forcing differs by relative norm 8.88e-18. These
roundoff differences are recorded, not described as changed physics
or falsely claimed to be bit-identical arrays.

The :download:`numerical record <../validation/gap_assembly_2026-10-01.json>`
retains both totals, signed normal/curl terms, coordinates, source hashes,
dependency versions and the measured sensitivities. Reproduce with the
parent and command in :ref:`gap-joint-endpoint-energy-refinement`, setting
``--degrees 4096 --cap-degree 192 --endpoint-base-degree 768
--profile-pairs 5 --startup-offsets 0 .001 .01`` and the energy/work
orders above. Reuse the baseline E6144/W5120 matrices. On each matching
checkpoint/replay, run ``check_mage_gap_history.py --startup-integrals``
with ``--seed-normal-tolerance 1e-8 --seed-offsets .02
--derivative-step 2.5e-5``; the diagnostic refinements change only the
named tolerance or spacing. Large replay files still need a durable
archive; the numerical summary does not pass G6.

The targeted physics suite passed 340 tests. The separate symbolic and
boundary-work selection passed 70; the JAX-selected algebra/load suite
passed 103. Changed regional/history paths passed 39 NumPy-selected and
47 JAX-selected tests, plus the added blocking and cache-preservation
regressions. CPU-only diagnostics retain their declared NumPy tests.
Ruff checks/formatting and the strict Sphinx build pass. These checks do
not complete G2--G6. No new full ribbon/volume pass is claimed here:
the controlled surface defect must not be hidden by accurate ribbon
transport or a matrix energy balance.

.. _gap-fixed-forms-state-refinement:

Separating state resolution from field evaluation
-------------------------------------------------

There is a direct reason to test the lower potential space. Let w be
a test magnetic-potential jump, in the same units as u=[V]/a, with
zero test current in the gap and zero upper potential trace. Its
magnetic pairing and boundary work are

.. math::

   \langle b_w,\dot b\rangle_B
       ={a^3\over\mu_0}\int_{S^2}w\,\dot b_r(a)\,d\Omega,
   \qquad
   -\int_I K_w\cdot E_I\,dS
       =-{a^3\over\mu_0}\langle\operatorname{curl}_S E_I,w\rangle,
   \qquad K_w=-{\widehat r\times\nabla_\Omega w\over\mu_0}.

Thus the potential rows test normal Faraday against the retained w.
The second pairing includes footprint distributions if E_phi jumps;
piecewise differentiation that drops those jumps is not the same
equation. This explains what a finite trial solve enforces. It does
not establish pointwise Faraday, density of the trial spaces in the
required trace domain, or the separate current/endpoint equations.

For a nested trial injection T, the controlled state experiment uses
the *same* physical forms:

.. math::

   H_T=T^THT,\qquad W_T=T^TWT,\qquad F_T=T^TF.

Each reference equilibrium and both startup histories are re-solved.
No already computed history is projected as a substitute for evolution.
``check_mage_endpoint_space.py`` now accepts a compact parent and
checks containment using the saved polynomial embedding. Caps,
current coordinates and upper traces are retained. The expanded
histories keep the parent's coordinates for the independent field
audit. A small physical regression checks that restricting full and
compact forms gives the same magnetic histories, changes and time
integrals; a noncontained trial space is rejected.

The separate ``check_mage_gap_history.py --inner-field-degree``
control changes only the lower current-field evaluation cutoff. It
retains the coefficients of a single saved table, the analytic
singular tails, both solved histories and the normal magnetic term.
This avoids conflating degree with the different angular source orders
in older comparisons of separately generated tables. It is an
evaluation sensitivity check, not a re-solved assembly or a bound on
the omitted harmonic tail.

The native state comparison holds projection cutoff 4096, cap degree
192, energy order 6144, lower-work order 5120, current tables, upper
space, forcing and loads fixed. Assemble the degree-1024 compact
closed state, then restrict its forms to degrees 512 and 768, retaining
the same ten endpoint profiles. The embedding residual norms are
5.72e-14 and 1.79e-13; no singular values are discarded. Exact affine
startup solves retain offsets 0, 0.001 and 0.01 seconds.

.. list-table:: Same physical forms, four unchanged +0.02-degree seeds
   :header-rows: 1

   * - Closed base degree
     - Evolved coordinates
     - 1 ms response maximum (T/s)
     - 10 ms response maximum (T/s)
   * - 512
     - 9610
     - 1.45653e-13
     - 1.53211e-15
   * - 768
     - 11402
     - 6.84785e-14
     - 1.36573e-15
   * - 1024
     - 13194
     - 1.10809e-15
     - 1.22441e-15

These are maxima of the absolute *time-mean normal-Faraday residual*,
not rates obtained by differencing output samples. Both signed terms
and both totals are retained. Reference maxima stay below 9.08e-17 T/s.
At the formerly failing theta=58.9089934274, phi=153-degree seed,
the 1 ms response residual falls from 6.84785e-14 to 9.71314e-16 T/s,
about seventyfold. This is strong evidence for a finite-state error
at that location, not a reason to replace the boundary law or fit an
electric-field correction.

The broader check retains **all 36 previously used neighborhood
probes**, with no movement or deletion. Comparing the fresh degree-768
and degree-1024 assemblies at these same integration orders, the 1 ms
response maximum falls from 6.84651e-14 to 5.06846e-15 T/s and the RMS
from 2.48317e-14 to 1.62921e-15 T/s: improvements of about 13.5 and
15.2 times. The new maximum occurs at theta=58.8889934274, phi=153
degrees, not the formerly worst +0.02-degree probe. The 10 ms maximum
changes much less, from 1.35458e-15 to 1.22441e-15 T/s. Reference maxima
remain below 1.29e-16 T/s. These wider comparisons use independent
assemblies; the four-probe table above uses restrictions of one set
of forms. Neither comparison is a full gate by itself.

At the four +0.02-degree probes, Newton tolerances 1e-8, 1e-9 and
1e-10 change the 1 ms response residuals by at most 3.17310e-16 and
2.10460e-17 T/s over the two increments. The electric curl values are
bit-identical. Thus the finite-state improvement is not an artifact
of that adaptive normal-field tolerance. This is not an uncertainty
bound for untested locations or other reconstruction approximations.
Repeating the same three tolerances at the four unshifted centres,
including the new worst probe, gives increments 3.17763e-16 and
2.10603e-17 T/s. This confirms the improvement at that point too.

The relative magnetic-energy norms of the 1 ms response-change
increments are 8.13e-6 and 1.08e-6. The much smaller 10 ms increments
are not monotone. The integrated algebraic residual stays below
5.67e-11 of the summed term norms; that is not the spatial residual
in the table. A fresh versus restricted degree-768 solve changes
the four seed residuals by at most 1.09e-16 T/s. Thus the difference
between independent assembly and fixed-form restriction is small
here, but not falsely claimed to be bit-identical.

The same-table current-field cutoff control uses the earlier fresh
degree-768 history. Degrees 3072, 6144 and 12288 give response maxima
6.99330e-14, 6.87067e-14 and 6.84651e-14 T/s at 1 ms. The last two
evaluation increments are 1.22630e-15 and 2.41666e-16 T/s, with the
normal magnetic values bit-identical. This independently distinguishes
the smaller field-evaluation floor from the larger state defect.

The interface result is different: the 1 ms response mean footprint
jump is 4.96916e-7, 3.62249e-7 and 3.62388e-7 V/m. Increasing the
closed base degree does not remove it. The previously measured
projection-cutoff and energy-integration sensitivities remain relevant.
Do not call the interface or complete reconstruction validated because
these off-interface seed equations improve. No full new ribbon or
volume check is claimed in this study, and the physical interpretation
of a millisecond transient retains the inertia-free qualification.

The :download:`numerical record <../validation/gap_space_2026-10-01.json>`
saves signed physical terms, both totals and their correction, all 36
probe locations, the common-form hash, table integration parameters,
source-code hashes and dependency versions. The large source tables
and replay files remain temporary; this does not pass the durable
archive requirement G6.

Reproduce the fine assembly using the parent in
:ref:`gap-joint-endpoint-energy-refinement` and
``check_mage_resolution.py --degrees 4096 --cap-degree 192
--endpoint-base-degree 1024 --profile-pairs 5 --energy-order 6144
--work-order 5120 --startup-offsets 0 .001 .01``.
Pass that checkpoint and its matrices to
``check_mage_endpoint_space.py --base-degree 512 --profile-pairs 5
--offsets 0 .001 .01``; repeat with base degree 768.
Audit each checkpoint/replay pair with ``check_mage_gap_history.py
--startup-integrals`` and ``--seed-normal-tolerance 1e-8
--derivative-step 2.5e-5``. Use ``--seed-offsets .02`` for the focused
comparison and offsets -0.08 through +0.08 in increments of 0.02
degrees for the complete neighborhoods. The normal-tolerance controls
use 1e-8/1e-9/1e-10; the separate current control uses
``--inner-field-degree 3072``, 6144 and 12288 on the same original
degree-768 history and table. All output stems are recorded in the
numerical record.

The changed paths and their independent current/energy/startup
identities pass 71 NumPy tests, 58 JAX tests and three additional
weak-equation identity tests. Ruff checks/formatting and the strict
Sphinx build pass. These are targeted checks, not a claim to have run
every repository test or to have completed the native acceptance gates.

.. _gap-startup-ratio-controls:

Why the footprint electric jump is difficult to resolve
-------------------------------------------------------

The quantity studied here is the spatial one-sided jump of tangential
electric field at the open/closed footprint, not a general failure of
electric-field convergence. The controls retain the instantaneous load
switch and its initial magnetic state. They impose no continuity
constraint, load ramp, fitted cancellation, smoothing or eigenmode
cutoff. Exact affine exponentials provide both instantaneous fields and
their time integrals; resolving output times does not change the ODE.

The sheet-law identity in :ref:`gap-startup-compatibility` gives a
specific initial-condition mechanism. With the normalized lower
magnetic-potential trace u and the increasing-theta jump convention,

.. math::

   [E_\varphi]
      ={\eta_H\widehat B_{0r}[B_\varphi]
         -\eta_P[\partial_\theta u]\over\mu_0}.

An unchanged old equilibrium preserves the two magnetic traces, but
changing the Hall/Pedersen ratio changes their electric cancellation.
The existing pilot changes :math:`\Sigma_H/\Sigma_P` from 0.6 to
0.36. The response latitude profile multiplies both conductances and
does not remove that change. This explains a nonzero initial right
trace without requiring a temporal jump in B or K. It does not by
itself establish that the resulting weak initial layer is resolved.

Re-solving the same degree-1024 closed space, ten endpoint profiles
projected through degree 4096, cap degree 192, energy order 6144 and
work order 5120 gives:

.. list-table:: Early total-response footprint jump
   :header-rows: 1

   * - Time after switch (s)
     - Maximum absolute instantaneous jump (V/m)
     - Maximum absolute signed time integral (V s/m)
   * - 0
     - 4.47764e-4
     - 0
   * - 1e-8
     - 4.39023e-4
     - 4.43380e-12
   * - 1e-7
     - 3.67606e-4
     - 4.06375e-11
   * - 1e-6
     - 1.02943e-4
     - 2.00440e-10
   * - 1e-5
     - 1.96112e-5
     - 5.18650e-10
   * - 1e-4
     - 1.47129e-6
     - 4.09661e-10
   * - 1e-3
     - 1.51209e-8
     - 3.62222e-10
   * - 1e-2
     - 3.90386e-9
     - 3.68278e-10

Maxima are over both footprints and the fixed two-degree longitude
grid; they need not occur at the same location. At the fixed northern
phi=114-degree probe the signed integral decreases between 10 and
100 microseconds. Its mean jump over that interval is -1.21098e-6 V/m,
even though the sampled jump is positive at both endpoints. Thus a
sign-reversing excursion lies between these samples. The integral
grows by only 1.67% between 1 and 10 ms, but it is **not** an integral
of the absolute jump and must not be described as monotone relaxation.
These short times diagnose the reduced equations, not physical gap
propagation that the model omits.

A fully re-solved load control keeps the response Pedersen conductance
at 6.25 S but changes its Hall conductance from 2.25 to 3.75 S,
preserving the reference ratio 0.6. Both retain the same response
latitude multiplier :math:`1+0.4\cos\theta`. Comparing the saved
native forms confirms bit-identical H, incoming F, continuations,
reference work and initial state. Only the response sheet law changes.

.. list-table:: Ratio-changing pilot versus ratio-preserving control
   :header-rows: 1

   * - Quantity, both footprints and sampled longitudes
     - Pilot ratio 0.36
     - Control ratio 0.6
   * - Initial maximum jump (V/m)
     - 4.47764e-4
     - 3.19739e-9
   * - 1 ms maximum instantaneous jump (V/m)
     - 1.52739e-8
     - 2.96492e-9
   * - 1 ms maximum signed integral magnitude (V s/m)
     - 3.62388e-10
     - 3.03184e-12
   * - 10 ms maximum signed integral magnitude (V s/m)
     - 3.69281e-10
     - 2.90868e-11

The control reduces the initial trace by about 140,000 times and the
1 ms integral by about 120 times. Its small accumulated mismatch is
of the same order as its reference trace error integrated over time.
The identity above predicts the initial cancellation exactly; this
is not merely a correlation in the numerical histories. At later
times both response resistance components differ, so the control is
not a decomposition of every transient into independent causes.
It supports a load-switch/interface-resolution explanation; it does
not validate the original switch by substituting the easier load.
The retained physical pilot still uses ratio 0.36.
This table uses the original pilot solve, whose initial state is
bit-identical to the control's. The finer-time replay above re-solves
the same full trial space through its saved polynomial embedding;
the two 1 ms integrals differ by 0.046%, and the 10 ms values by
0.272%. This small coordinate/factorization roundoff sensitivity is
retained in the record rather than described as bit-identical replay.

Restricting only the cap polynomials in these same physical forms,
and re-solving each equilibrium and history, separates another error:

.. list-table:: Cap resolution with closed representation and integration fixed
   :header-rows: 1

   * - Cap degree
     - Evolved coordinates
     - 1 ms maximum instantaneous jump (V/m)
     - 1 ms maximum signed integral magnitude (V s/m)
     - 10 ms maximum signed integral magnitude (V s/m)
   * - 48
     - 11178
     - 3.85144e-5
     - 2.99870e-8
     - 2.01820e-8
   * - 96
     - 11850
     - 2.79120e-6
     - 6.91175e-10
     - 7.93101e-11
   * - 192
     - 13194
     - 1.51209e-8
     - 3.62222e-10
     - 3.68278e-10

The initial response jump remains 4.4776e-4 V/m at all three cap
degrees. Positive-time traces improve substantially from the coarsest
case, but signed integrals are not monotone. In particular, degree 96
has a smaller 10 ms integral than degree 192 through cancellation;
it is not a more accurate solution merely because that number is small.
This is a reason to retain signed histories, multiple times and
independent spatial controls, not to select a favorable cap degree.

Finally, a separate controlled series retains closed base degree 768,
the same ten endpoint profiles, cap degree 192, energy order 9216 and
work order 5120. Increasing only the polynomial projection cutoff of
the endpoint profiles leaves 11402 evolved coordinates in each case.
Each energy, work, equilibrium and history is freshly assembled/solved;
the current tables, upper space, input fit and both physical loads stay
fixed.

.. list-table:: Endpoint representation at fixed state count and integration orders
   :header-rows: 1

   * - Projection cutoff
     - 1 ms maximum instantaneous jump (V/m)
     - 1 ms maximum signed integral magnitude (V s/m)
     - 10 ms maximum signed integral magnitude (V s/m)
   * - 4096
     - 3.02540e-8
     - 3.18288e-10
     - 3.25311e-10
   * - 6144
     - 6.53194e-8
     - 1.24350e-10
     - 1.44328e-10

The accumulated discrepancy decreases by factors 2.56 and 2.25 at
1 and 10 ms, while the instantaneous 1 ms trace grows by a factor
2.16. This supports a finite endpoint-representation contribution but
does not demonstrate uniform trace convergence. The two tables refine
different aspects of the representation; neither permits extrapolating
a monotone error estimate for the other. The degree-6144 case has not
yet had its own finer energy/work integration control. Prior controls
at degree 4096 do not bound that new quadrature error.

The evidence favors **initial interface incompatibility followed by a
resolution-sensitive fast adjustment** as the source of the stubborn
startup integral. It does not establish a missing exterior degree of
freedom, nor prove that every remaining defect is harmless numerical
error. A converged nonzero time-integrated interface source would still
fail Faraday consistency. Joint endpoint/cap convergence, independently
checked integration, and the frozen finite-area/volume tests remain
necessary for the original ratio-changing pilot. G3 is still partial.

All seven archived cases retain identical reference/response initial
states within each run and exactly zero initial magnetic changes.
Their relative integrated algebraic residuals are below 5.67e-11;
these are ODE checks, not independent Faraday residuals. The control
does not freeze the response: it has a nonzero evolved magnetic state.
The :download:`numerical record <../validation/gap_startup_2026-10-01.json>`
stores signed real-Fourier coefficients for both total jumps and their
Hall/Pedersen contributions, all offsets, sample maxima, fixed-location
histories, numerical source hashes, settings, and the preservation check.
Resynthesis verifies that the compact Fourier record retains every
sampled longitude value to roundoff; no phase or singular coefficient
is removed. Large NPZ dependencies are still temporary, so G6 remains
pending.

Reproduce the fine-time series by passing the degree-1024 checkpoint
and matrices from :ref:`gap-fixed-forms-state-refinement` to
``check_mage_endpoint_space.py --base-degree 1024 --offsets
0 1e-8 1e-7 1e-6 1e-5 1e-4 .001 .01``. Its independent
``--cap-degree 48`` and ``--cap-degree 96`` controls use offsets
``0 .001 .01`` and the same parent forms; outputs remain expanded in
the original cap-192 coordinates for the unchanged field evaluator.
For the ratio control use the original full parent with
``check_mage_resolution.py --degrees 4096 --cap-degree 192
--endpoint-base-degree 1024 --energy-order 6144 --work-order 5120
--reuse-assembly`` pointing to those original matrices, add
``--response-conductance 6.25 3.75``, and use the fine-time offsets
with ``--startup-offsets``. For the last table directly assemble
``--degrees 4096`` and ``--degrees 6144`` with
``--endpoint-base-degree 768 --cap-degree 192 --energy-order 9216
--work-order 5120 --startup-offsets 0 .001 .01``. All output stems
are in the numerical record. The existing history audit's
``--startup-rates`` and ``--startup-integrals`` modes independently
evaluate each saved replay.

The diagnostic changes add explicit response-conductance and cap
controls, reject forms/checkpoints with different loads, and losslessly
compress large assembly/checkpoint files. No production physics or
Kompe code changes in this round. Thirteen diagnostic tests and 62
regional/local-induction tests across NumPy and JAX pass, including
fresh-versus-reused physical assembly, matching compact/full subspaces,
analytic vector sheet-law checks and manufactured exponential/induction
identities. Ruff and strict Sphinx checks also pass. This is not a
full repository-suite run or full native model acceptance.

.. _gap-settled-junction:

Settled Hall-coupled junction test
----------------------------------

``scripts/tools/check_junction_frequency.py`` isolates the spatial
junction without a conductance switch, initial layer or time integrator.
It solves the existing magnetic-work equations for complex phasors,

.. math::

   (i\omega H-W)\widehat x=\widehat f,
   \qquad W=-K^T R_I K-G^T ZG,

with physical surface quadratures understood. The unchanged upper load
is the local full impedance, not a connected exterior. All paired and
independent terminating sheets remain; neither continuity nor a fitted
cancellation is imposed on the electric field. The Cholesky transform
uses the physical magnetic metric, without regularization or discarded
eigenmodes.

This standalone benchmark uses a=6500 km, R=13000 km, M=8e15 T m^3,
eta_P=0.1 ohm, eta_H=0.06 ohm and upper v_A=1e6 m/s. A smooth ideal
m=1 drive has spherical components

.. math::

   \widehat d=10^{-3}
     (-\tfrac12\sin\theta\cos\theta\cos\varphi,
       \cos^2\theta\cos\varphi,-\cos\theta\sin\varphi)
       \quad\mathrm{V/m}.

Only its tangential part enters the upper law. Its displayed normal
part verifies the bounded ideal extension, including the grazing limit.
The angular frequencies are 0.01, 0.1 and 1 rad/s. These are numerical
tests of the reduced equations, not a claim that neglecting propagation
is physically valid at every frequency.

Independent rectangles cross each footprint and the upper equator.
Their latitude half-widths are 4, 1 and 0.25 degrees; longitude half-width
is 12 degrees about phi=37 degrees. Edge quadrature is split at the
interface without moving or sampling it. Faraday compares

.. math::

   i\omega\widehat\Phi+\oint\widehat E\cdot dl,
   \qquad \widehat\Phi=\oint\widehat A\cdot dl.

The lower magnetic flux comes from the actual regional Newton layer's
vector potential plus smooth finite-gap images. It does not use the
truncated free Br, the solved matrix equation or the electric field.
Upper flux uses the independently resolved harmonic continuation.
Signed real and imaginary terms, exact one-sided electric-jump
coefficients, average boundary work and the solved coordinates are saved.
The final run additionally records outward integrated FAC from Ampere
circulation, including the separating sheet. This is an area observable,
not a pointwise FAC at the idealized sheet.

The gap check transports the complete magnetic rate on northern-cap,
southern-cap and conjugate ribbons, compares the mapped E with the other
endpoint law, and checks seed normal Faraday. Independent spatial
differences check divergence and perpendicular curl at off-interface
volume points. A small ribbon residual alone still does not validate
the seed equation or distributional interface condition.

The records are the :download:`lower-space sweep
<../validation/junction_frequency_2026-10-01.json>`,
:download:`combined refinement
<../validation/junction_frequency_fine_2026-10-01.json>` and
:download:`endpoint refinement
<../validation/junction_frequency_endpoint_2026-10-01.json>`.
Their settings give the complete command arguments; no native input or
temporary Green table is required. The first sweep refines only the
lower potential degrees 16/32/64, keeping current and upper spaces fixed.
The subsequent controls refine the current field, source/energy
quadratures and upper potential. The final work assembly uses bounded
point batches; an independent regression checks equality with the
earlier all-at-once quadrature. This changes workspace, not equations.

Analytic regression tests cover loop signs and units, detection of an
unmatched electric jump, magnetic flux of an m=1 solid harmonic,
integrated-current orientation, complex conjugation in average work,
and agreement with an independently integrated Hall-coupled ODE.
These tests distinguish the independent field checks from a tiny
algebraic residual. The experiment does not pass the native G1--G6
contract or establish a general Hall-coupled existence theorem.

The fixed-current, fixed-upper-space sweep gives these lower-footprint
results. Loop residuals here are divided by the larger magnitude of
the two Faraday terms, not by their sum or cancelling difference.
The table uses 48-point edge quadrature and the worst of the three
frequencies at the northern footprint (the symmetric southern result
agrees). Jump amplitudes are the largest signed-Fourier coefficient
over both footprints and frequencies, not a longitude supremum.

.. list-table:: Settled junction with unchanged loads
   :header-rows: 1

   * - Lower degree
     - Electric jump coefficient (V/m)
     - 4-degree loop residual
     - 1-degree loop residual
     - 0.25-degree loop residual
   * - 16
     - 1.31065e-7
     - 0.32254%
     - 2.19401%
     - 4.75375%
   * - 32
     - 2.16261e-8
     - 0.01170%
     - 0.17588%
     - 1.63005%
   * - 64
     - 5.98064e-9
     - 0.00126%
     - 0.01835%
     - 0.19371%

Not every individual width improves monotonically at low resolution.
The reduction is nevertheless present without any initial transient;
the electric mismatch cannot all be attributed to the earlier switch.
The upper residual is essentially unchanged by this lower refinement,
which separates its representation error from the footprint error.

With lower degree still 64, jointly refining current degree 4 to 8,
current-field degree 128 to 256, source order 48 to 96, radial panels
16 to 32 and upper potential degree 64 to 96 reduces the relative
endpoint-vector ribbon residual from 2.18e-4 to 3.02e-6 at omega=0.01.
The finer run's residual over all three frequencies is at most 4.10e-6.
This is a combined representation control, not an attribution to a
single changed parameter. Lower narrow-loop errors remain nearly
unchanged, motivating refinement of the lower potential itself.

These results support a consistent Hall-coupled absorbing-interface
solution for this drive; they do not require adding exterior transmission
or changing the constitutive equations. They do not show that the
independent absorber reproduces a connected magnetosphere. That remains
a separate physical approximation, whatever the numerical accuracy.

The final endpoint refinement retains current degree 8 and current-field
degree 256, increases lower degree to 128, upper degree to 192 and
harmonic continuation to 1024, and uses assembly quadrature 1024.
Its largest electric-jump Fourier coefficient is 1.56923e-9 V/m.
At 96-point edge quadrature, the largest relative residual over the
three frequencies is:

.. list-table:: Final finite-loop Faraday checks
   :header-rows: 1

   * - Latitude half-width
     - Lower footprint
     - Upper equator
   * - 4 degrees
     - 0.000164%
     - 0.0000170%
   * - 1 degree
     - 0.001867%
     - 0.012641%
   * - 0.25 degrees
     - 0.020640%
     - **0.271065%**

The maximum 48-to-96 quadrature change is 0.0000651 percentage points
at the lower footprint and below 4e-12 percentage points at the upper
equator. The conservative aggregated Newton flux-error estimate adds
less than 0.001 percentage points to each lower residual. These are
integration checks, not bounds on representation or physical error.
The lower loops satisfy the 0.1% diagnostic target in this benchmark;
the narrow upper loop at omega=0.01 does **not**. The latter also fails
after resolving its edge quadrature, so more contour nodes are not the
answer. Its residual decreased under upper-space/field refinement but
has not passed the target. Do not replace it with a favorable wider loop.

At ribbon order 8 the final endpoint-vector relative residual is at
most 4.11e-6; increasing ribbon order from 4 to 8 changes the mapped
field by at most 1.15e-6 of the endpoint norm. The independent magnetic
checks give perpendicular curl below 4.24e-4 of total curl and
radially scaled divergence below 1.48e-8 of the field norm on the
declared probes. These finite-probe checks and their quadrature
sensitivity are retained separately from interface-loop residuals.

The direct conclusion is narrower and more useful than full acceptance:
the Hall-coupled footprint mismatch improves without a startup and
without changing the absorber. The outstanding finite-loop check is
localized to the upper grazing trace. Separate its magnetic-continuation
and boundary-field evaluation error from upper trial-space error before
another large native transient run. These results do not establish that
every remaining error is numerical, but they provide no reason to add
exterior fluid dynamics or an arbitrary latitude transition.

The original diagnostic and related current, potential, energy and
impedance identities passed 229 focused NumPy/JAX tests. No production
or Kompe code was changed; the general curved workflow remains disabled.

.. _gap-upper-field-isolation:

Upper-field error isolated
--------------------------

The next check freezes every coefficient of the final periodic solution.
``scripts/tools/check_junction_evaluation.py`` independently varies the
upper flux continuation and the Green evaluation of the current-generated
boundary field. It never re-solves or fits that state. The replay recovers
the original flux-rate and circulation phasors to below 4e-13 V.

Increasing potential continuation from 1024 to 4096 changes the normalized
flux rate by less than 6.5e-7 percentage points on these loops. This is
far too small to explain the 0.271% residual. Increasing current-field
degree from 256 to 1024, with source quadrature separately resolved,
changes the narrow-loop electric circulation by about 0.495% of the
larger Faraday term at omega=0.01. The signed residual changes direction.
A better evaluation of an old solution is not itself a better solution:
the old coefficients solved the work equation with the coarser field.

The :download:`frozen-state sweep
<../validation/junction_evaluation_2026-10-02.json>`,
:download:`finer field sweep
<../validation/junction_evaluation_fine_2026-10-02.json>` and
:download:`independent quadrature check
<../validation/junction_evaluation_quadrature_2026-10-02.json>`
retain the signed terms and source settings. At field degree 2048,
doubling Green quadrature from 384 to 768 changes the normalized electric
circulation by less than 1.1e-7 percentage points. Field-degree refinement,
not just quadrature refinement, is necessary here.

The :download:`consistent boundary-field re-solve
<../validation/junction_frequency_current_refined_2026-10-02.json>`
keeps lower degree 128, upper degree 192, current degree 8, all 1834 state
coordinates, potential continuation 1024 and the original volume-energy
calculation. Only the boundary Green evaluation changes from degree
256/order 96 to degree 1024/order 384. That same finer boundary field
enters both the work assembly and the independently evaluated loops.
No continuity constraint, artificial damping, new exterior state,
singularity floor or changed drive is introduced.

The :download:`upper trial-space re-solve
<../validation/junction_frequency_upper_refined_2026-10-02.json>`
then doubles the upper potential degree to 384, retaining all the other
settings. At 48-point edge quadrature the worst residual over the three
frequencies is:

.. list-table:: Upper-loop Faraday residual, normalized by the larger term
   :header-rows: 1

   * - Latitude half-width
     - Old field, upper degree 192
     - Finer field, upper degree 192
     - Finer field, upper degree 384
   * - 4 degrees
     - 0.0000170%
     - 0.0000895%
     - 0.0000519%
   * - 1 degree
     - 0.012641%
     - 0.0004874%
     - 0.0003141%
   * - 0.25 degrees
     - 0.271065%
     - 0.0082760%
     - 0.0113470%

The narrow-loop error is not monotone with upper trial degree; it must
not be described that way. Both refined solves satisfy the declared
0.1% diagnostic target. Their upper magnetic-flux rates differ by less
than 2.6e-6% of the Faraday-term scale, and their electric circulations
by at most 0.003072% on these loops. The final lower-footprint residual
is at most 0.020422%, with electric-jump Fourier coefficients below
1.527e-9 V/m. The 24-to-48 edge-quadrature change is below 0.000504
percentage points on the lower loops and 9e-12 percentage points on
the upper loops. The aggregated lower Newton error estimate contributes
less than 0.000928 percentage points. These are observed numerical
sensitivities, not rigorous error bounds.

Finally, the :download:`frozen replay of the refined state
<../validation/junction_evaluation_resolved_2026-10-03.json>`
holds all 2410 solved coefficients fixed. Increasing current-field
evaluation from 1024 to 2048 changes upper electric circulation by at
most 0.008751 percentage points of the original Faraday-term scale.
With degree-2048 current evaluation and degree-4096 potential
continuation, the worst upper residuals are 0.000000220%, 0.0002308%
and **0.002597%** for half-widths 4, 1 and 0.25 degrees respectively.
Increasing potential continuation alone from 1024 to 4096 changes the
normalized flux rate by less than 0.00000109 percentage points. This
is a frozen-state evaluation check, not another re-solve or a claim
of monotone convergence. It strengthens the finite-loop result while
keeping evaluation error distinct from solution-space error.

Why this checks an equation, not just passivity
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For an arbitrary upper potential test w, Green's identity gives the
magnetic-metric row

.. math::

   (H\dot x)[w]=-\frac{R^3}{\mu_0}
       \int_{S^2}w\,\dot q_M\,d\Omega.

Its boundary current is :math:`g_w=\widehat r\times\nabla_\Omega w/\mu_0`.
Surface integration by parts gives

.. math::

   -R^2\int_{S^2} g_w\cdot E_t\,d\Omega
    =\frac{R^3}{\mu_0}\int_{S^2}
       w\,\operatorname{curl}_S E_t\,d\Omega.

Consequently its work equation enforces
:math:`\int w(\dot q_M+\operatorname{curl}_S E_t)d\Omega=0`
in the retained test space. The corresponding lower identity has the
opposite orientation. An independent manufactured-field regression
checks both identities, with arbitrary magnetic rates and electric
fields that deliberately do **not** satisfy Faraday. It checks the
equality of their nonzero residuals, including signs and radius factors,
not merely a solution of the assembled matrix equation.

Finite test spaces do not imply pointwise or finite-loop agreement;
the independently integrated loops above remain necessary. The isolated
re-solves keep the volume-energy quadrature fixed to attribute the
boundary error. They are not a new convergence certificate for that
metric, the full gap electric reconstruction, native MAGE histories,
or the inertia-free physical timescale regime. The evidence now supports
keeping the chosen boundary model and carrying the independently resolved
boundary evaluation into the next complete gap/native check, rather
than changing the physics to remove this particular residual.

The replay, potential, current, energy and impedance regression set
passes 271 tests across NumPy and JAX. Ruff lint/format checks and the
warning-as-error Sphinx build pass. These changes are confined to
diagnostics, regression tests and documentation; neither the production
model nor Kompe was changed.

.. _gap-practical-resolution:

Practical resolution and full-gap checks
----------------------------------------

The 2026-10-03 sweep separates trial-space size from the resolution used
to evaluate its magnetic field. It changes neither the absorber nor the
sheet law, adds no damping, and retains the native load-switch initial
state. The conclusion remains **partial validation**, not release approval.

Settled Hall benchmark
~~~~~~~~~~~~~~~~~~~~~~

The :download:`three-level potential sweep
<../validation/junction_full_gap_2026-10-03.json>` holds current degree 8,
upper potential degree 192, and boundary-field degree/order 1024/384 fixed.
On the 0.25-degree half-width lower loop, the maximum residual over the
three frequencies is 1.576%, 0.193% and 0.0204% at lower degrees 32, 64
and 128, respectively. These are divided by the larger magnitude of the
two Faraday terms, not their sum. The state counts are 970, 1258 and
1834. This is not a need for thousands of independently evolving latitude
modes; the separate high-degree field evaluation still has a real cost.

The :download:`degree-64 full-gap check
<../validation/junction_practical_gap_2026-10-03.json>` independently
differentiates the actual magnetic field and reconstructed electric field
at three fixed volume probes. It includes the full regional Newton
potential, harmonic image, current-generated poloidal field, paired sheet
and terminating-sheet contribution. Across the three frequencies:

* Full volume Faraday has a relative norm at most 7.44e-6.
* The error remaining after the independently evaluated transported seed
  defect is removed is at most 4.11e-8 at derivative step 1e-4. This is a
  transport check, not removal of a defect from the solution.
* Ampere's law, including the magnitude of the regular current carried
  by the terminating modes, has relative error at most 4.24e-4.
* Radially scaled magnetic divergence is below 7.7e-10.

Halving the differentiation step reproduces these scales. Increasing
ribbon order 4 to 8 at lower degree 128 reduces the full Faraday norm
from 2.77e-5 to 2.70e-6; accurate endpoint transport must not be confused
with the full local curl equation. These finite probes do not establish
uniform accuracy at a singular interface. Degree 64 still fails the
narrow-loop 0.1% target; degree 128 is the supported settled candidate
for those loops, not a demonstrated universal resolution choice.

Native resolution and cost
~~~~~~~~~~~~~~~~~~~~~~~~~~

The fixed :download:`prepared native input
<../validation/mage_input_2026-10-03.json>` and
:download:`coefficient arrays <../validation/mage_input_2026-10-03.npz>`
now contain snapshots 1098--1108, degree 20/order 6, with their original
irregular times. Input preparation can run without first evolving the
older shell model, using ``check_mage_impedance.py --prepare-only``.
No native data are refitted between the resolution runs.

The first case uses the declared unequal Hall/Pedersen change and
latitude-dependent response load, starting both totals from the same
reference equilibrium. The all-time endpoint checks include 30 distinct
time/rate-side columns: knots, midpoints and both sides of interior knots.
There is no deletion of startup from the saved evidence. The post-startup
numbers below isolate a persistent error from the initial layer; they
are **not** a replacement acceptance window or a new normalization.

At fixed lower/cap/upper potential degrees 32/16/96, current refinement
8 to 16 reduces the post-first-knot lower normal-Faraday RMS from
0.0165 to 0.000370 nT/s in the reference and from 0.0186 to 0.000204 nT/s
in the response. Current degree 24 reduces these to 0.000161 and
0.000148 nT/s. Upper residuals fall from about 0.00106 to 0.000014 nT/s.
These are absolute residuals over the same fixed probes and times,
not percentages of a nearly stationary instantaneous rate.

Refining potential degrees to 64/32/192 and doubling their quadratures,
with current degree 16 unchanged, gives lower residuals 0.000111 and
0.0000924 nT/s. Both current and potential representation matter; it
would be wrong to attribute the entire failure to one of them. The
initial response derivative does not converge monotonically in this
pointwise check. Its time-integrated weak checks remain separate.

The jointly refined current-24, potential-64/32/192 candidate has 5220
coordinates and takes about seven minutes for assembly and history.
It **does not give uniform improvement**: post-first-knot lower residuals
are 0.000170 and 0.000170 nT/s, and their peak-in-time RMS values are
0.000388 and 0.000382 nT/s. The maximum individual late probe residuals
are 0.000895 and 0.000937 nT/s. Its reference peak lower magnetic-rate
RMS is only 0.0175 nT/s, so the remaining defect is not negligible merely
because its dimensional number is small. Upper residuals improve to
about 0.0000086 nT/s. The initial response residual increases from
about 0.0582 to 0.105 nT/s rather than passing a classical pointwise
startup check.

This is a failed practical native candidate, not evidence that still more
potential coordinates must be added. The Green field and energy
quadratures were held fixed in this state-space study; their independent
accuracy must be isolated before interpreting the plateau or proposing
a larger state. The complete native G2/G3 gates have not passed.

The :download:`independent native final-time full-gap audit
<../validation/mage_current16_gap_final_2026-10-03.json>` at current degree
16 and potential degrees 32/16/96 finds volume Faraday errors of 5.48%
and 2.20% of the respective magnetic-rate norms. The mismatch from the
transported lower seed defect is only 3.60e-7 and 2.43e-7 of those norms.
This identifies a boundary seed-accuracy problem in that candidate; it
does not certify that a more accurate seed has already been obtained.
The small transport error cannot waive the large actual Faraday defect.

The :download:`jointly refined final-time audit
<../validation/mage_current24_potential64_gap_final_2026-10-03.json>` reduces
those volume Faraday norms to 1.48% and 0.871%. Endpoint electric-field
matching is below 3.45e-7 relative, while the transported-seed identity
error is below 3.90e-7. Crucially, the independently differentiated
magnetic field also has **0.787% and 0.774% Ampere residuals**, relative
to the prescribed current-rate source. The diagnostic reuses the curl
already calculated with magnetic divergence; it checks magnitude, not
just alignment with B0. This additional field-reconstruction error must
be resolved too. A good ribbon identity and an excellent boundary E match
are therefore not sufficient evidence of full gap consistency.

The :download:`joint candidate's integrated startup
<../validation/mage_current24_potential64_integrated_startup_2026-10-03.json>`
retains the exact original initial state and held load. At four seconds,
the response residual on the nine lower ribbon seeds is 0.00215 nT RMS,
against a magnetic-change RMS of 1.035 nT. This instantaneous ratio is
explanatory, not the frozen acceptance scale. The smaller potential
candidate gives 0.00230 nT on the same check. No ramp or new equilibrium
has been substituted to remove the startup problem. The saved finite-space
magnetic field and sheet current are exactly continuous at zero; at one
microsecond their changes divided by time agree with the initial right
rates to about 1.2e-6 and 6.3e-7 relative in the smaller candidate.

Axisymmetric loads preserve absolute Fourier order, including the two
real phases coupled by Hall. Factoring and evolving these exact physical
blocks avoids artificial cross-sector roundoff from a global whitening
and repeated full dense exponentials. Longitude-dependent loads retain
the full coupled solve. A 2516-coordinate native replay took 69.1 seconds
for assembly and history versus 345.9 seconds for the dense control;
the total histories differ by less than 5.9e-13 in magnetic-energy norm.
These are observed workstation timings, excluding reusable Green-table
construction, not a portable performance guarantee. The 4908-coordinate
potential-refined case took about six minutes. Memory batching changes
workspace, not the quadrature points or equations.

The diagnostic readers now honor the actual saved boundary table and
its source quadrature independently of the volume table. Regression
tests exercise both the common-table and separately refined-table
checkpoint formats, and compare the block exponential histories with
independent integration of the full physical operator.

Reproduction and remaining gates
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The CPU diagnostics use ``PYTHONPATH=.:src:../kompe/src`` with
``OPENBLAS_NUM_THREADS=1``, ``OMP_NUM_THREADS=1`` and
``VECLIB_MAXIMUM_THREADS=1``. The native JSON reports retain the exact
assembly settings, geometry, input assumptions and sample sides. Green
tables are generated by ``check_gap_reconstruction.py`` with current
degrees 8, 16 or 24 and order 6; the volume table uses field degree 128,
16 radial panels, Green order 48 and source order 96. The separate
boundary-only table uses field degree 512, Green order 192 and source
order 256. Every assembly enables the analytic boundary singularities.

The :download:`compact measurement and settings record
<../validation/gap_practical_summary_2026-10-03.json>` links all five native
resolution cases, retains their actual timings, dimensional residuals,
checkpoint locations, fixed measurement conventions and current diagnostic
source hashes. It explicitly records the native acceptance failure.

The large Green tables and physical-operator checkpoints are retained
locally under ``simulation/validation-gap-2026-10-03/``; that directory
is ignored by Git. The compact reports and fixed input arrays are under
``docs/validation/``. Local retained binaries are not a claim that the
portable archive/restart gate G6 has been completed.

No fully passing native candidate has been established. The remaining
requirements include all declared finite-area and interface checks with
their independent error budgets, the abrupt-startup weak balance,
independently integrated native energy/work, the longitude-dependent and
wind cases, and the supported save/reload/backend workflow. Passing the
targeted NumPy/JAX and symbolic suites does not replace those experiments.

.. _gap-frozen-field-input:

Frozen-field reconstruction and input fidelity
----------------------------------------------

These 2026-10-03 checks retain the 5220-coordinate native candidate,
its input coefficients, initial condition and both total solutions.
They do **not** re-solve a more favorable problem. The new
``check_mage_gap_history.py --magnetic-only`` route differentiates the
potential, ordinary-current, paired-sheet and independently terminating
sheet fields separately. It checks Ampere and divergence, not Faraday.
The ordinary volume audit remains available and is not replaced by it.

Magnetic reconstruction, not more dynamical coordinates
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

At the same four off-interface final-time probes, the norm of
``curl(Bdot)-mu0*jdot`` divided by the specified current-source norm is:

.. list-table:: Frozen-state Ampere residuals
   :header-rows: 1

   * - Volume evaluation
     - Reference
     - Response
   * - Degree 128, saved 16-panel radial interpolant
     - 0.7875%
     - 0.7744%
   * - Degree 128, direct Green quadrature 48
     - 0.9088%
     - 0.8874%
   * - Degree 128, direct Green quadrature 96
     - 0.9088%
     - 0.8874%
   * - Degree 256, direct Green quadrature 96, source order 192
     - 0.2775%
     - 0.2807%
   * - Degree 512, direct Green quadrature 96, source order 384
     - 0.05521%
     - 0.06171%

The raw signed terms and each field contribution are retained in the
:download:`table audit <../validation/mage_magnetic_table_2026-10-03.json>`,
:download:`direct order-48 audit <../validation/mage_magnetic_direct48_2026-10-03.json>`,
:download:`direct order-96 audit <../validation/mage_magnetic_direct96_2026-10-03.json>`
and :download:`degree-256 audit <../validation/mage_magnetic_direct256_2026-10-03.json>`.
The subsequent :download:`degree-512 audit
<../validation/mage_magnetic_direct512_2026-10-03.json>` retains the same
state, times and four probes. Its total magnetic-rate change from
degree 256 is 0.00951% and 0.00621% for reference and response.
The source quadrature used for the sheet fields stays 96 in the first
three cases; no boundary quadrature or source order is inferred from a
field degree. These instantaneous ratios diagnose reconstruction only;
they are not a replacement for the contract's frozen history scales.

The largest individual residual comes from the terminating-sheet field.
Replacing the radial interpolant does not fix that defect. Doubling
direct radial quadrature changes total magnetic-rate values by only
3.4e-9 relative at these probes. A :download:`halved differentiation step
<../validation/mage_magnetic_table_halfstep_2026-10-03.json>` changes the
baseline curl by less than 1.9e-11 of the current-source norm. Neither
radial Green integration nor the diagnostic stencil explains the plateau.

The finite reconstruction retains an analytic toroidal sheet field and
its truncated poloidal closure. Solenoidality is built into that pair;
the unresolved horizontal curl still has to converge. Small field error
does not imply equally small derivative error. Here the direct degree-128
to degree-256 change in **total magnetic rate** is only 0.0296% and
0.0193%, although its Ampere residual is larger. This supports separating
field-evaluation accuracy from evolving state size. It does not certify
all spatial points, interfaces or times, nor a sub-0.1% curl residual.

Degree 512 brings the **aggregate** curl residual below 0.1% at these
four probes. It does not pass G3: refinement uncertainty is not yet
within the contract, and aggregation hides local relative errors.
At the third probe, where the local current rate is much smaller,
the curl residual divided by that local source is still 23.7% and
7.47%. The reports retain signed dimensional terms at every probe;
neither this local instantaneous normalization nor the aggregate
normalization replaces the declared frozen per-observable scales.

The direct Green route contracts the saved current coordinates before
integration, avoiding a new field table or a new state. It is a diagnostic
reference, not the recommended per-step evaluator: these runs took about
112 seconds at order 48 and 531 seconds at degree 256 on this host,
versus about two seconds for the saved-table magnetic check. Converged
operators would be prepared and reused, not reconstructed at every step.

Energy and forcing are separate questions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :download:`independent potential-energy audit
<../validation/mage_frozen_potential_energy_2026-10-03.json>` evaluates 15
actual fields: both states, the response rate and nonzero-time mean
changes at offsets 0, 0.001, 0.1 and 4 seconds. Doubling the regional
Newton energy quadrature from 768 to 1536 changes their normalized Gram
by at most 5.62e-8. This tests these fields and cross terms, not a bound
on the entire inverse operator or energy/work balance over a history.
The :download:`combined frozen-energy audit
<../validation/mage_frozen_energy_2026-10-03.json>` also checks the current
sector, retaining volume/paired/terminating cross terms and the same
finite magnetic reconstruction. Doubling its panels, angular order and
radial order from 16/96/6 to 32/192/12 changes the normalized Gram by
only 2.28e-11 on these fields. This makes energy **quadrature** an unlikely
explanation for the measured plateau. The unresolved field tail and
the full inverse operator are not tested by that agreement.

The new input diagnostic differentiates the mapped ReMIX potential,
compares E as well as voltage, and forms the actual imposed quantity
``d = E_reference,t - Z*g_reference``. Its reference E is an explicitly
labelled **interpolated-potential derivative**, not native GAMERA edge
EMF. Halving its differentiation step changes global E RMS by at most
0.061% of the reference scale. This bounds only the step sensitivity
of this diagnostic, not the physical accuracy of that proxy.

The :download:`fixed-order input audit
<../validation/mage_input_fidelity_2026-10-03.json>` exactly reproduces
the saved degree-20/order-6 voltage and magnetic coefficients. The
:download:`longitude-refined audit
<../validation/mage_input_fidelity_m12_2026-10-03.json>` changes only the
input approximation; none of its fits has been substituted into a saved
gap history. Maximum snapshot relative global RMS errors are:

.. list-table:: Native input approximation, not model-equation residuals
   :header-rows: 1

   * - Degree / longitude order
     - Voltage
     - E versus potential-derivative proxy
     - Tangential B versus cell-to-face reconstruction
     - Affine drive
   * - 20 / 6
     - 7.71%
     - 26.24%
     - 29.18%
     - 27.52%
   * - 32 / 6
     - 1.99%
     - 11.04%
     - 13.32%
     - 11.87%
   * - 48 / 6
     - 1.43%
     - 9.04%
     - 9.50%
     - 8.35%
   * - 48 / 12
     - 0.52%
     - 7.70%
     - 7.49%
     - 6.36%
   * - 64 / 12
     - 0.43%
     - 7.37%
     - 6.08%
     - 5.20%

The source's equatorward potential rings are exactly zero in both
hemispheres at all eleven snapshots. Extending them by zero therefore
does **not** create a voltage jump. The coverage edges map to upper
colatitudes 82.129 and 97.871 degrees; the zero-extended belt occupies
13.816% of source-grid area. Its slope changes can still be difficult
for a smooth global expansion. The degree-20 fit gives up to 0.394 mV/m
RMS E inside that belt, where the mapped source is zero; degree 48/order
6 reduces this to 0.0194 mV/m. These are absolute errors: division by
the zero source there would be meaningless.

The finite-ideal grazing constraint changes global E by at most 0.645%
of the source scale at degree 20. It is not the dominant input loss.
Removing it would permit nonzero E_theta at the dipole equator and
an unbounded ideal normal extension. The diagnostic unconstrained fit
is only an attribution control, not a proposed admissible boundary.

An additional admissible control minimizes area-weighted E error in
the **same** constrained potential space. At degree 20/order 6 its
E error is 26.19%, versus 26.24% for voltage fitting; the drive error
is essentially unchanged. At degree 64/order 12 it gives 6.40% E error
and 5.15% drive error, versus 7.37% and 5.20%. Changing the fitting
objective alone therefore does not recover the missing native structure.
There is no justification here for replacing the existing fit with
another solver option and calling the input issue solved.

Time matching is unchanged: the original irregular knots are retained,
with a zero-order-held drive and both rate sides at interior knots.
The final input sample bounds the last interval rather than replacing
its left limit. The largest adjacent fitted-drive change is about
0.389 mV/m RMS. Temporal E steps do not require magnetic-state jumps;
no input ramp or deletion of startup has been introduced. Accuracy
between native snapshots is still a separate, unmeasured input error.

Conclusions and reproduction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

An arbitrary fixed input must still satisfy the model's equations when
solved accurately. Input projection loss cannot excuse Ampere or Faraday
defects. Conversely, a converged solution of the saved degree-20 forcing
must not be presented as an accurate reconstruction of all native MAGE
structure. The current reports support **both** distinctions.

The next input representation should be judged by boundary-drive or
resolved-work accuracy, not voltage RMS alone. A direct evaluation of
the mapped, piecewise source at work quadrature points can avoid an
unnecessary intermediate global fit, but its interpolation derivatives,
coverage edges and admissibility must be explicit. That alternative
has not yet been implemented or validated; silently substituting it
would change the prescribed experiment. No new smoothing is justified
by the present audit.

For the existing checkpoint ending in
``native-current24-m6-D64-C32-U192-assembly.npz``, the magnetic audit uses
``--time-indices -1 --magnetic-only --direct-potential-tolerance 1e-7``.
The direct cases add ``--direct-current-order 48`` or ``96``; the refined
case additionally uses ``--current-field-degree 256 --source-order 192``.
The degree-512 case uses ``--current-field-degree 512 --source-order 384``
with the same direct order 96.
Each report records the unchanged assembly metadata and the distinct
evaluation settings. Run ``check_mage_input.py`` on the prepared input
JSON with ``--degrees 20 32 48``, or ``--longitude-order 12 --degrees 48 64``.
The input reports retain source hashes and all snapshot/region values.

The full native acceptance gates remain unpassed. These checks narrow
the remaining work; they do not enable the production curved workflow.

.. _gap-frozen-acceptance:

Frozen native acceptance decision
---------------------------------

The :download:`all-time footprint audit
<../validation/mage_frozen_footprints_refined_2026-10-03.json>` retains
the same 5220-coordinate checkpoint, both total histories and their
correction. Its 30 samples include all eleven native knots, midpoints
and both held-input rate limits. Both hemispheres retain m=0..6 and
both real phases at the same 2- and 5-degree half-widths. This is a
necessary subset of G3, not the contract's full spatial measurement set.

Normal-trace cutoffs are 1024, 2048 and 4096; independent electric/weak
quadrature orders are 256, 512 and 1024. Refinement changes neither the
state nor its initial condition, input fit, load, time holding or
current-generated boundary field. The latter still uses its saved
degree-512 table. These SH cutoffs are **diagnostic field evaluation**,
not additional evolving variables.

The :download:`dimensional budget and decision
<../validation/mage_footprint_acceptance_2026-10-03.json>` is generated
by ``scripts/tools/check_footprint_acceptance.py``. For each test it
freezes the larger peak physical-side magnitude from the coarsest row
of the :download:`pilot audit
<../validation/mage_frozen_footprints_2026-10-03.json>`; reference and
response have separate scales, and the correction uses their maximum.
This is a retrospective assessment against the fixed numerical target,
not a preregistration of the original experiment.

Uncertainty here sums the last-two-increment estimates for both
diagnostic axes. It retains increments of the two physical terms
separately before summing, so cancelling rate/curl errors cannot create
a pass. It is not an infinite-tail bound, a state-discretization error
bound, or an estimate for the unchanged boundary-field approximation.
The JSON explicitly records those unassessed refinements.

.. list-table:: Total-reference weak Faraday over the complete history
   :header-rows: 1

   * - Half-width
     - Largest residual / frozen scale
     - Estimated uncertainty at that measurement
     - Result for this subset
   * - 2 degrees
     - 0.47384%
     - 0.000421 percentage points
     - Fails 0.1% target
   * - 5 degrees
     - 0.01718%
     - 0.00000229 percentage points
     - Passes these finite tests

The worst 2-degree reference test is northern sin(6 phi), 44.5655 s
after initialization, not the initial right limit. Of its 780
reference measurements, 72 fail even after subtracting the estimated
uncertainty; 708 pass both residual and uncertainty requirements.
The correction is substantially more accurate at that time. It may
not conceal the total-reference failure.

At that same failing time, separate normal-source projection controls
raise its quadrature from 4096 to
:download:`8192 <../validation/mage_failing_footprint_projection8192_2026-10-03.json>`
and :download:`16384 <../validation/mage_failing_footprint_projection16384_2026-10-03.json>`.
The largest change in either physical term, over the tests and both
totals, is 3.43e-21 T/s; the failing residual is 7.51e-16 T/s.
The projection quadrature does not explain this failure. This control
is at the named time only, not an all-time projection-error bound.

Startup: continuity is necessary, but not sufficient
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :download:`integrated startup audit
<../validation/mage_frozen_startup_footprints_2026-10-03.json>` uses the
unchanged affine exponential replay at offsets 0, 1e-6, 0.001, 0.1,
1 and 4 s. It checks

.. math::

   \Delta b_r+\operatorname{curl}_S\int_0^t E_I\,dt=0.

Its dimensional budget is the same frozen rate budget times t, not a
new scale fitted to each window's residual. The zero window is exactly
zero and is tested without dividing by zero. Both magnetic states
remain continuous; no initial reset, load ramp, field smoothing or
deleted time interval is used.

The 2-degree response still has a 12.31% scaled residual at 1e-6 s
and 7.43% at 0.001 s. At 5 degrees the corresponding maxima are
0.461% and 0.360%. These exceed even residual-minus-estimated-uncertainty
budgets. Later windows improve strongly: the 5-degree tests pass at
0.1, 1 and 4 s. Several 2-degree positive-time windows remain limited
by normal-trace diagnostic uncertainty. Consequently neither the
allowed temporal E jump nor exact finite-space magnetic continuity
by itself establishes the startup Faraday balance. The unresolved
physical propagation time is a separate applicability limitation,
not permission to waive a reduced-equation check.

Implementation and remaining decision
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The current projection now retains only matching Fourier phases and
uses Kompe's pointwise component map and gather/adjoint. This removes
stored exact-zero couplings; it does not remove modes or alter the
current embedding. Analytic grazing-log coefficients can contract the
requested fields before radial/SH expansion. Independent quadrature,
analytic cap limits, batched application, adjoints and materialization
are tested on NumPy and JAX. The footprint reader also now distinguishes
the common boundary table from a separately refined lower table, and
uses the recorded boundary-source quadrature rather than volume order.

The :download:`unchanged degree-128 native magnetic check
<../validation/mage_magnetic_compact128_2026-10-03.json>` agrees with
the earlier direct order-96 calculation to 4.2e-17 relative in field
values and 6.2e-14 in curl. On this host the diagnostic took about
101 s versus 250 s previously. These are run timings, not an isolated
performance benchmark. The mathematical construction is unchanged.

The broad gap-physics suite passes 722 NumPy tests, and the focused
portable projection/reconstruction/field-line suite passes 151 JAX
tests. These code-level results do not replace the failed native check.
The acceptance evaluator has negative controls for shared errors,
cancelling diagnostic errors, unfinished reports and zero startup.

**Do not call this full model validation or enable production yet.**
The next numerical change must address the saved solution and/or its
boundary-field representation, with a new solve if the evolution
operator changes, rather than repeatedly raising the weak-test
quadrature. G2's complete observables, G3's other spatial checks,
G4's independent full-history energy/work, G5's other native loads and
wind, and G6's supported workflow remain required. No threshold or
governing equation has been changed to turn this failure into a pass.

.. _gap-native-boundary-resolve:

Native boundary re-solve and independent work check
---------------------------------------------------

The incoming arrays, eleven native times, initial reference-equilibrium
prescription, both sheet loads and upper impedance remain unchanged.
The :download:`refreshed pilot
<../validation/mage_native_pilot_2026-10-03.json>` records a SHA-256
digest of the exact stored input arrays. Re-solved comparisons may
change numerical coordinates and resolutions, but must preserve that
digest and all physical metadata. Budgets remain those of the original
coarse pilot; they are not renormalized to each new solution.

Two controls distinguish state space from magnetic-field evaluation.
Doubling the closed-region potential degree from 64 to 128, while
retaining cap degree 32 and boundary-field degree 512, only reduces
the worst reference residual from 0.474% to 0.403%. Its
:download:`all-time decision
<../validation/mage_closed128_acceptance_2026-10-03.json>` still fails.
Re-evaluating the old state with a finer boundary field also does not
remove the discrepancy: the evolution operator must be rebuilt.

Instead, retaining all 5220 evolving coordinates and re-solving with
boundary-field degree 1024 gives the
:download:`new all-time footprint measurements
<../validation/mage_boundary1024_footprints_2026-10-03.json>` and
:download:`unchanged-budget decision
<../validation/mage_boundary1024_acceptance_2026-10-03.json>`:

.. list-table:: Total-reference refinement, not correction-only evidence
   :header-rows: 1

   * - Half-width
     - Worst residual / frozen scale
     - Uncertainty at that measurement
     - Passing measurements
   * - 2 degrees
     - 0.03323%
     - 0.000419 percentage points
     - 780 / 780
   * - 5 degrees
     - 0.000614%
     - 0.00000839 percentage points
     - 780 / 780

Both totals and the correction pass at every positive saved time,
including both rate limits at interior native knots. The only failing
sample is the response's initial right limit: its maxima remain 12.34%
and 0.461% at the two widths. The initial reference equilibrium does
not satisfy the changed Hall/Pedersen matching condition. A classical
initial magnetic derivative is not required, but a converged weak
time-integrated startup still is. No load ramp, changed initial state,
threshold adjustment or discarded interval has been used.

This isolates an important error source in the positive-time native
calculation. It is not yet a three-level convergence certificate for
all fields, a full G3 pass, or a release decision. Normal cutoffs
1024/2048/4096 and weak quadratures 256/512/1024 still provide the two
independent diagnostic-increment estimates for each solved history.

A third, otherwise unchanged 5220-coordinate re-solve uses boundary
degree 2048. Its :download:`all-time decision
<../validation/mage_boundary2048_acceptance_2026-10-03.json>` again
passes every reference measurement and every positive-time response
measurement. The 2-degree worst reference residual is now 0.00594%;
the 5-degree value is 0.000442%. Thus the isolated degree-512/1024/2048
reference sequence is 0.474%, 0.0332%, 0.00594% at 2 degrees, with
unchanged state dimension. This is considerably stronger evidence than
one favorable post-processing evaluation.

However, the maximum 1024-to-2048 change in the 2-degree reference
electric-curl term is still 0.0381% of its frozen test scale (the
normal-rate term changes by at most 0.000245%). Those are distinct
field/evolution sensitivities, not part of the normal-cutoff and weak
quadrature error estimate in each JSON. The two-increment full
refinement certificate therefore remains incomplete; do not read the
finite residual passes as all-axis acceptance. The abrupt initial
response residual remains approximately 12.3% at 2 degrees and 0.462%
at 5 degrees, confirming that boundary-field refinement alone does not
resolve the startup.

The independent :download:`full-history energy/work audit
<../validation/mage_native_work_2026-10-03.json>` uses the older
degree-512 boundary checkpoint. ``check_mage_work.py`` never reads its
stored H or work matrices. It separately integrates the potential
energy, the complete reconstructed current field and each physical
boundary-power term for all 30 samples of both totals. Potential
orders are 256/512/1024; current volume quadratures use refinement
factors 1/2/3; boundary orders are 256/512/1024. The upper-potential
tail is retained through degree 8192.

All 60 power-balance measurements pass. Maximum scaled residuals are
2.18e-8% (reference) and 1.25e-6% (response); maximum estimated
quadrature uncertainties are 9.91e-7% and 5.22e-5%, respectively.
Hall self-work is at floating-point zero. This verifies independent
integration and signs for the saved finite reconstruction, not its
unrefined degree-128 volume-field tail. In particular, a good energy
balance cannot repair or waive the spatial Faraday startup failure.

Cap coordinates: conditioning, not regularization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A separate cap-degree 32-to-64 refinement initially failed the physical
energy Cholesky factorization. Increasing its independent energy
quadrature from 768 to 1536 and 3072 did not cure the issue: the m=6
diagonally normalized Gram has a smallest eigenvalue at floating-point
roundoff. See the :download:`original-coordinate diagnostic
<../validation/mage_cap64_energy_2026-10-03.json>`. This is not evidence
for negative continuum magnetic energy, and does not justify a diagonal
shift or a singular-value cutoff.

The cause is the coordinate choice near the poles. All cap traces have
the form ``sin(theta)^abs(m) * v²`` times a polynomial, where
v²=(mu²-c²)/(1-c²). Their latitude L2 weight is proportional to

.. math::

   v^5(1-v)^{|m|}\,{(1+v)^{|m|}\over |\mu|}.

For nonzero m, ``--cap-coordinates polar-weighted`` therefore uses
normalized Jacobi polynomials :math:`P_k^{(|m|,5)}`, with the same v² and polar
factors. This spans **exactly the same finite cap space**, with no
fitted profiles, discarded modes, new state or physical coefficient.
The axisymmetric profiles stay unchanged. Direct recurrence evaluates
the new polynomials; multiplying ill-conditioned old fields by a large
connection matrix would not be an adequate implementation.

The :download:`three-level energy diagnostic
<../validation/mage_cap64_polar_energy_2026-10-03.json>` gives m=6
minimum normalized eigenvalues 0.00258823, 0.00258809 and 0.00258807.
All sectors remain positive. Positivity alone is not a quadrature
accuracy certificate; the separate physical-energy refinements remain
required.

Tests independently construct the invertible polynomial connection and
check gradients, SH continuation, interface jumps, energy and Newton
normal/flux integrals. A separate two-dimensional Biot--Savart integral
also checks the direct volume field, its vacuum curl/divergence and
one-sided sheet traces. These checks run on both NumPy and JAX. Saved
metadata identifies the coordinate family explicitly, and every native
history/startup/field/energy reader uses that declaration. Existing
checkpoints without it retain their original integrated coordinates.

The corresponding cap-degree-64 native re-solve has 6052 coordinates,
with closed degree 64 and boundary-field degree 1024 unchanged. Its
:download:`all-time footprint decision
<../validation/mage_cap64_acceptance_2026-10-03.json>` lowers the
worst reference residual to 0.00589% at 2 degrees and 0.000833% at
5 degrees. Both totals and the correction pass at all positive saved
times. This combines cap refinement with the invertible coordinate
change; it is not a same-space native coordinate-equivalence experiment.

The :download:`exact integrated startup decision
<../validation/mage_cap64_startup_acceptance_2026-10-03.json>` is less
favorable and must remain visible:

.. list-table:: Response startup residual / unchanged window budget scale
   :header-rows: 1

   * - Integration window
     - 2-degree residual
     - 5-degree residual
   * - 1 microsecond
     - 9.158%
     - 0.4387%
   * - 1 millisecond
     - 7.687%
     - 0.3675%
   * - 0.1 second
     - 0.06872%
     - 0.002744%
   * - 1 second
     - 0.007358%
     - 0.0002393%
   * - 4 seconds
     - 0.002176%
     - 0.0001255%

These columns show residuals, not complete decisions. At 2 degrees,
the 0.1- and 1-second windows still fail the diagnostic-uncertainty
requirement, despite residuals below 0.1%. All tests pass at 4 seconds;
the 5-degree tests also pass at 0.1 and 1 second. The exact zero window
passes without a denominator floor. Small-time improvement is not
uniform or sufficient: do not replace the failing microsecond and
millisecond checks with the favorable later windows. No classical
initial derivative is claimed, and no physical sub-transit-time
interpretation is inferred from this numerical stress test.
The :download:`startup replay and continuity measurements
<../validation/mage_cap64_startup_replay_2026-10-03.json>` retain the
signed electric jumps and magnetic/sheet-current changes separately.
Both changes are exactly zero at the initial window; continuity does
not by itself pass the independent integrated Faraday check.

The full-history magnetic check does not yet pass locally
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The cap-64 candidate's :download:`independent magnetic audit
<../validation/mage_cap64_magnetic_history_2026-10-03.json>` retains all
30 samples, both totals and the four fixed volume probes. It evaluates
the lower potential by its direct Newton layer, uses degree 512 for
the current field, direct radial Green order 96 and source order 384.
Fourth-order differences of the physical fields independently measure
curl and divergence; these differences are diagnostics, not operators
used to evolve the simulation. The stored result separates potential,
regular-current, paired-sheet and terminating-sheet contributions.

The :download:`local summary
<../validation/mage_cap64_magnetic_history_summary_2026-10-03.json>`
shows why an aggregate norm is insufficient. Each percentage below is
the largest vector Ampere residual over the history divided by that
probe's peak physical source magnitude over the history. It is a
descriptive local scale, not a newly preregistered acceptance budget.

.. list-table:: Local curl(b_dot) minus mu0*j_dot
   :header-rows: 1

   * - Colatitude, radius
     - Reference
     - Response
   * - 25 degrees, 7200 km
     - 0.00548%
     - 0.00626%
   * - 75 degrees, 7800 km
     - 31.1%
     - 4.62%
   * - 100 degrees, 8600 km
     - 39.0%
     - 43.7%
   * - 155 degrees, 7600 km
     - 0.00308%
     - 0.00130%

The closed-line probes carry much smaller currents than the cap probes,
but their relative errors cannot be hidden by the stronger cap signal.
Their maximum absolute residuals are below 9e-20 T/(s*m). The
potential contribution has a maximum curl residual below 1e-27
T/(s*m); the current-generated terms dominate. Radius-scaled divergence
is below 4.7e-9 of each probe's peak magnetic-rate magnitude, consistent
with the reconstruction's solenoidal construction. This does not
establish equally accurate Ampere or force-free behavior.

This degree-512 evaluation is finer than the degree-128 volume field
used in the energy assembly. It does not re-solve or change the saved
state. Earlier cutoff controls established a current-field derivative
error, but do not supply an all-time local error bound for this new
candidate. The result therefore leaves a concrete second obstacle in
addition to startup: independent current-field reconstruction must be
accurate locally, including weak-current regions. Merely transporting
E by ribbon induction, or passing energy and footprint tests, cannot
waive that obligation. No full-volume Faraday pass is inferred here.

A useful independent control is now available for the paired sheet.
The :download:`native double-layer comparison
<../validation/mage_cap64_paired_layer_2026-10-03.json>` evaluates its
unchanged coefficients using the existing harmonic double-layer field,
not its truncated poloidal SH reconstruction. Surface/image/reflection
orders are (48,16,8), (96,32,12) and (192,48,16). This representation
has no volume curl away from its current sheet. The maximum sampled
curl is below 2.7e-26 T/(s*m), compared with approximately 4e-20 for
the degree-512 canonical paired-sheet field. Field values approach a
fixed difference of about 5.48e-16 T/s from that canonical evaluation.

This demonstrates a representation error for that component using
the same physical sheet and native history. It does not remove the
regular-volume-current or terminating-sheet defects, change the
evolution matrices, or establish full Faraday consistency. It supports
developing a better resolved current-field evaluation before adding
new physical state or blindly increasing every state-space cutoff.

.. _gap-current-curl-spectrum:

Closing check: current-source truncation versus radial integration
-------------------------------------------------------------------------------

The :download:`regular-current spectrum
<../validation/mage_regular_current_spectrum_2026-10-03.json>` makes the
local diagnosis more specific. For the regular volume-current part,
write the evaluated magnetic field as

.. math::

   b_L=T+P_L,\qquad
   \nabla\times P_L=\mu_0\Pi_L j_{\rm df},\qquad
   r_L=\nabla\times T+\mu_0\Pi_L j_{\rm df}-\mu_0 j.

Here T is the analytic surface-toroidal field, P_L is the poloidal
Green field, and Pi_L retains the horizontal divergence-free current
harmonics through degree L. The radial Green equation gives the middle
identity; the sign and radial units also have independent manufactured
tests. Thus the last expression predicts the angular curl error without
performing the radial Green integration. It is a diagnostic identity,
not permission to replace the measured curl by its prescribed source.

The check retains both totals and both rate sides at saved indices
4, 6 and 8. These contain all four probes' previously worst residual
samples. The source coordinates and physical inputs are unchanged.
At L=512 the prediction differs from the independently differentiated
regular-current Green field by at most 2.05e-26 T/(s*m), whereas that
field's maximum residual is 3.14e-20 T/(s*m). Radial Green quadrature
and differentiation therefore do not explain its dominant error on
these samples. This does not establish their accuracy everywhere else.

The :download:`three-step differentiation control
<../validation/mage_magnetic_derivative_refinement_2026-10-03.json>`
also checks all three current contributions, not only the regular one.
Using the same degree-512 fields and selected samples, halve the angular
and fractional radial step from 1e-4 to 5e-5 and then 2.5e-5.
The largest changes in a component field's vector curl residual are
2.60e-26 and 5.67e-27 T/(s*m), while the residuals reach 4.54e-20.
The underlying :download:`half-step
<../validation/mage_magnetic_h05_2026-10-03.json>` and
:download:`quarter-step
<../validation/mage_magnetic_h025_2026-10-03.json>` reports retain the
signed fields, curls, divergences and physical sources. The comparison
excludes the potential component because the original report used a
different potential evaluator. It confirms that the current-field
failures are not chiefly finite-difference diagnostic error. Those
differences are never used to evolve the magnetic state.

.. list-table:: Predicted regular-current error at the weak-current probes
   :header-rows: 1

   * - Field degree
     - 75 degrees: reference / response
     - 100 degrees: reference / response
   * - 512
     - 11.01% / 1.632%
     - 12.20% / 12.81%
   * - 1024
     - 2.307% / 0.342%
     - 3.712% / 3.897%
   * - 2048
     - 2.556% / 0.378%
     - 2.442% / 2.557%

These percentages retain each probe and total's full-history physical
source scale from the earlier local audit; the denominator is not
recomputed for the selected samples or each new cutoff. They concern
the regular current only, not the full residual including both sheets.
There is improvement, but not monotone convergence at every probe and
not a demonstrated 0.1% local accuracy. The degree-2048 row predicts a
projection error; it is not a new re-solved trajectory or a complete
degree-2048 magnetic evaluation.

The reusable diagnostic is ``regular_current_curl_spectrum`` in
``scripts/tools/check_mage_gap_history.py``. Its regression differentiates
the full Green field independently at two cutoffs and verifies both
the predicted **nonzero** curl error and the solenoidal identity.
To include the spectrum alongside an actual field audit, run::

   python scripts/tools/check_mage_gap_history.py \
     simulation/validation-gap-2026-10-03/native-current24-m6-D64-C64-U192-B1024-polar-assembly.npz \
     --magnetic-only --time-indices 4 6 8 \
     --direct-current-order 96 --current-field-degree 512 --source-order 384 \
     --derivative-step 0.000025 --current-curl-degrees 128 256 512 1024 2048 \
     --output current-spectrum-with-field.json

This evidence, together with the independent paired-sheet double layer,
favours improving the current-field representation over increasing every
evolving space or modifying the boundary physics. A replacement must
preserve both curl and divergence, both boundary traces and the magnetic
energy/work pairing. Making curl exact while transferring its error
into divergence is not a fix. Neither is smoothing the current source.
The remaining startup, volume-Faraday, observable-convergence and workflow
gates still require their own passing evidence.

Verification for this closing round: 1141 tests passed in the broad
NumPy-selected equation/native-audit suite, followed by the new
current-spectrum regression. The JAX-selected equation/reconstruction
selection passed 186 tests, including intentionally CPU-only symbolic
cases. Ruff formatting/lint and the warnings-as-errors Sphinx build
also pass. These are implementation checks, not substitutes for the
failed native acceptance gate.

.. _gap-current-flux-layers:

Direct current layers and a graded startup trial space
------------------------------------------------------

The next change addresses the diagnosed magnetic representation error,
without modifying the prescribed current. Define

.. math::

   f={a\sin^2\theta\over r},\qquad
   \beta={\mu_0\mathcal M\alpha\over a^2},\qquad
   b_s^*=a\,H(f-s)\nabla\varphi.

Then :math:`\nabla\times b_s^*=a\delta(f-s)\nabla f\times\nabla\varphi`.
Integrating these sheet fields against :math:`\beta(s)\,ds` gives the
same volume current :math:`\alpha B_0`. The magnetic double-layer
potential supplies the divergence-free correction and zero-normal
Neumann conditions on the **actual** inner and outer spheres. Closed
sheets join their two inner footpoints; open northern and southern
segments terminate independently on the existing upper sphere.
This introduces no new magnetic amplitudes, exterior state, source
smoothing, fitted correction or changed load.

The implementation is ``dipole_current_layer_field_operator`` in
``dipole_junction.py``. It integrates in flux, splitting at each
observation flux. A sinh-graded meridional rule resolves the nearby
sheet kernel. Cap integration uses :math:`u=\sqrt{1-f/f_c}` so its
Jacobian cancels the current basis's integrable :math:`1/u` factor.
Axisymmetric fields retain their exact toroidal reconstruction.
For nonzero longitude order, the physical sheet is evaluated directly;
only its smooth boundary image uses solid harmonics. An independent
Kelvin-image evaluation checks that image representation. This is a
setup calculation returning a reusable backend-native ``LinearMap``,
not a new field solve on each application.

For terminating modes, their volume contribution is represented in
the **same** current basis and combined with the two oppositely signed
half-sheets. The axisymmetric terminating field is kept whole because
its isolated volume contribution has unbalanced net radial current.
Tests compare the split source with the original physical current,
and compare a smooth volume integral with an independent analytic
Poisson solution, including both Fourier phases. Curl and divergence
are independently differentiated; moving quadrature is not assumed
to preserve these identities exactly at finite resolution.

The :download:`full-history layer audit
<../validation/mage_cap64_layer_history_2026-10-03.json>` retains all
30 samples, both total solutions, and the original four interior
probes. Flux order 32, meridional order 192 and image degree 192 give:

.. list-table:: Maximum vector Ampere residual over the same history
   :header-rows: 1

   * - Probe colatitude
     - Canonical reference / response
     - Direct-layer reference / response
   * - 25 degrees
     - 0.00548% / 0.00626%
     - 0.000000689% / 0.000001593%
   * - 75 degrees
     - 31.13% / 4.62%
     - 0.000002103% / 0.000000586%
   * - 100 degrees
     - 39.00% / 43.69%
     - 0.000006491% / 0.000006254%
   * - 155 degrees
     - 0.00308% / 0.00130%
     - 0.000000105% / 0.000000174%

Each denominator is the same probe/total's full-history maximum norm
of :math:`\mu_0\dot j`; the saved sources agree exactly between the
two audits. The maximum component residual drops from 8.88e-20 to
8.04e-24 T/(s*m). Radius-scaled divergence divided by each probe and
total's peak magnetic-rate norm is at most 2.60e-7. The largest change
in the magnetic-rate field itself is 0.00357% of its local history
scale. Thus small errors in field values can conceal large errors in
their derivatives. These are interior evaluation checks, **not** a
new time history or validation of singular boundary traces, magnetic
energy tails or full Faraday mapping.

The :download:`flux-order-48 control
<../validation/mage_cap64_layer_flux48_2026-10-03.json>` changes only
the flux quadrature. Its worst relative vector curl residual is
0.00000295%, and its largest magnetic-field change from order 32 is
4.22e-9 of the corresponding probe/total's peak norm. A separate
:download:`meridional-order-256 and half-derivative-step control
<../validation/mage_cap64_layer_surface256_h05_2026-10-03.json>` gives
a worst relative curl residual of 0.00000653% and a field change below
3.74e-10 of that scale. Radius-scaled divergence is below 4.01e-7
across these controls. The second control changes two numerical
parameters together; it is not an independent two-axis error bound.
Both preserve the physical sources and all histories. Their metadata
identifies the direct layer, not the unused saved harmonic field table.

Reproduce the measured audit with::

   python scripts/tools/check_mage_gap_history.py \
     simulation/validation-gap-2026-10-03/native-current24-m6-D64-C64-U192-B1024-polar-assembly.npz \
     --magnetic-only --current-field layers \
     --flux-order 32 --sheet-order 192 --image-degree 192 \
     --direct-potential-tolerance 1e-7 --output current-layers.json

Startup is a different approximation problem. The experimental
``--closed-coordinates sine-graded`` trial uses

.. math::

   \mu=c\sin(\pi x/2),\qquad
   u_k=N_k{(1-x^2)^2P_k^{(2,2)}(x)\over2(k+1)},\qquad
   N_k=\sqrt{{(2k+5)(k+3)\over8(k+2)}}.

Its finite endpoint slope includes a square-root derivative correction
in physical distance. This concentrates resolution at both closed-side
footprints, without selecting a resistivity-dependent profile or
changing the equation. It **changes the finite trial space**, unlike
the invertible polar-weighted cap basis change. The coordinate choice
therefore accompanies saved states and cached forms. Energy, boundary
work, forcing and equilibrium are reassembled and the startup is
re-solved. The input step and common initial reference equilibrium are
unchanged. Newton sources, footprint jumps and quadratures use the
same coordinate and exact Jacobian. Independent weak projection,
Biot--Savart, energy and one-sided-jump tests cover this representation.
It must pass the fixed startup balance before it can replace the
current default; extra endpoint resolution is not itself acceptance.

The :download:`64/64 graded startup audit
<../validation/mage_sine64_startup_footprints_2026-10-03.json>` and its
:download:`fixed-budget decision
<../validation/mage_sine64_startup_acceptance_2026-10-03.json>` fail.
The 2-degree response residual is 14.77% at 1 microsecond and 0.81%
at 1 millisecond. Refining both potential regions to degree 128 gives
the :download:`128/128 audit
<../validation/mage_sine128_startup_footprints_2026-10-03.json>` and
:download:`decision
<../validation/mage_sine128_startup_acceptance_2026-10-03.json>`:
the corresponding residuals decrease to 1.064% and 0.00347%.
All 5-degree tests pass, including the zero window and 1 microsecond.
The 2-degree set still does not pass. In addition to its earliest
residual, the conservative normal-evaluation uncertainty remains too
large in some later windows: a raw residual below 0.1% is not sufficient.
The reference totals pass throughout both experiments.

An :download:`independent energy-quadrature audit
<../validation/mage_sine128_startup_energy_2026-10-03.json>` checks 19
normalized state, rate and mean-change fields, including the initial
right limit and the 1-microsecond window. Orders 1024 and 4096 differ
from the order-2048 assembly by at most 1.94e-8 and 2.39e-9 in its
normalized Gram. This supports the potential-energy integration for
those fields, not the unmeasured current-field energy tail. It does
not explain away the failing footprint equation.

The graded startup runs are reproducible through
``scripts/tools/check_mage_resolution.py`` with the unchanged native
64/64 polar-cap parent, ``--closed-coordinates sine-graded``,
``--degrees 64 --cap-degree 64`` or ``--degrees 128 --cap-degree 128``,
``--energy-order 2048 --work-order 3200``, and
``--startup-offsets 0 0.000001 0.001 0.1 1 4``. The footprint reports
use normal degrees 1024, 2048, 4096 and electric quadrature orders
256, 512, 1024. Every report records the coordinate convention;
incompatible cached forms are rejected even when their shapes match.

Holding the cap degree at 128 and increasing only the closed degree
to 256 gives 10,212 evolving coordinates. The
:download:`startup audit with normal cutoffs through 8192
<../validation/mage_sine256_cap128_startup_footprints_2026-10-03.json>`
and its :download:`decision
<../validation/mage_sine256_cap128_startup_acceptance_2026-10-03.json>`
retain the same initial-state recipe, loads, source tables and time
windows. The worst 2-degree total-response residual is now 0.04704%,
at 1 microsecond, below the 0.1% target. All 5-degree measurements
pass. No 2-degree measurement fails beyond estimated uncertainty,
but four total-response measurements and two correction measurements
remain inconclusive under the separate uncertainty cap. This is
not yet a passing whole-set startup decision.
This audit uses normal cutoffs 2048, 4096, 8192, normal projection
order 8192, and electric quadrature orders 256, 512, 1024.

The :download:`higher-normal diagnostic
<../validation/mage_sine256_cap128_startup_normal16384_2026-10-03.json>`
uses cutoffs 4096, 8192, 16384 and projection order 16384 on the
**unchanged** saved startup. Its :download:`joint decision record
<../validation/mage_sine256_cap128_startup_crosscheck_2026-10-03.json>`
retains both completed audits. All 156 measurements per total and
correction pass on the 2-degree band: the largest response residual
is 0.04705%, with 0.001502% estimated uncertainty at that measurement.
The earlier audit already passes all 156 measurements per state on
the 5-degree band, where its worst response residual is 0.004710%.
These are the same frozen dimensional scales, 0.1% equation budget
and 0.01% uncertainty cap, including the exact zero window.
The input, load step, initial-state recipe and solved coefficients
have not changed between these two diagnostic audits.

The wider band's degree-16384 evaluation is aliased at quadrature
order 256. Orders 512 and 1024 agree closely again, but the conservative
two-increment rule correctly leaves that **higher-cutoff 5-degree
audit inconclusive**; it is not relabelled as passing. The recorded
passing 5-degree study uses its own three normal levels through 8192
and three quadrature levels. At common normal degrees 4096 and 8192,
doubling the source-projection order changes the normal term by at
most 1.23e-11 of the frozen scale. That is a separate one-increment
control, not a complete independent three-level projection study.

Thus the diagnosed startup discrepancy now has passing finite-scale
evidence at both specified band widths. The degree 16384 is an
independent normal-trace diagnostic, **not** 16384 evolving potential
coordinates. The trial still has closed degree 256, cap degree 128,
and 10,212 total evolving coordinates. These passes do not establish
the untested full observable set, current-field energy tail, singular
boundary limit, or the complete volume/boundary electric reconstruction.

Repeating the :download:`19-field potential-energy quadrature check
<../validation/mage_sine256_cap128_startup_energy_2026-10-03.json>` on
this 256/128 trial gives maximum normalized Gram differences of
1.94e-8 (order 1024) and 2.39e-9 (order 4096) from the independently
saved order-2048 assembly. This includes the early response rate and
mean-change directions; it does not measure the current-field tail.

The same cached forms have also been evolved over all eleven native
input knots, producing 21 saved states and 30 diagnostic rate samples
after retaining both sides of interior knots. The input arrays, energy
matrix and both potential-continuation arrays are identical to the
startup trial. The two total solutions share their initial state
exactly; its difference from the separately saved startup equilibrium
is 8.46e-15 in relative Euclidean norm, from solving a vector versus
multiple right-hand sides in the same triangular change of coordinates.

The :download:`direct-layer magnetic audit of this new history
<../validation/mage_sine256_cap128_layer_history_2026-10-03.json>`
retains the four original interior probes and all 30 samples. Its
largest vector Ampere residual is 0.00000648% of the corresponding
probe/total's peak source norm; the maximum component residual is
8.05e-24 T/(s*m). Radius-scaled divergence remains below 2.60e-7 of
the local peak magnetic-rate norm. This transfers the interior magnetic
result to the new solved history, but still does not replace its
harmonic energy/boundary assembly or validate ribbon electric fields.

Reproduce the full replay from the saved startup forms with::

   python scripts/tools/check_mage_resolution.py \
     simulation/validation-gap-2026-10-03/native-current24-m6-D64-C64-U192-B1024-polar-assembly.npz \
     --degrees 256 --cap-degree 128 --closed-coordinates sine-graded \
     --energy-order 2048 --work-order 3200 \
     --reuse-assembly simulation/validation-gap-2026-10-03/native-D256-C128-sine-startup-matrices.npz \
     --prefix simulation/validation-gap-2026-10-03/native-D256-C128-sine-history

The :download:`full-history footprint audit
<../validation/mage_sine256_cap128_history_footprints_2026-10-03.json>`
and :download:`fixed-budget decision
<../validation/mage_sine256_cap128_history_acceptance_2026-10-03.json>`
use normal degrees 2048, 4096, 8192, projection order 8192, and
quadrature orders 256, 512, 1024. All 754 positive-time measurements
per state and band pass, including both rate limits at interior knots.
The largest positive-time 2-degree residuals are 0.0008523% for the
reference and 0.0001971% for the response; the 5-degree residuals are
smaller. All 780 measurements per state pass on the 5-degree band.

On the 2-degree band, the reference passes all 780 measurements,
the response passes 778, and the correction passes 779. The remaining
measurements are at the initial right-hand rate: response
``south_sin2`` and ``south_sin5``, and correction ``south_sin2``.
They are inconclusive under the fixed uncertainty rule, not failures
beyond estimated uncertainty. The largest raw response residual is
0.1055%, with 0.01678% uncertainty. The passing integrated startup
checks above establish their stated time-window balance; they do not
relabel this instantaneous result or prove a bounded initial derivative.
The entire native gate therefore remains incomplete.

.. _gap-steady-initialization:

Steady initialization is not a load switch
------------------------------------------

The earlier replay solved the reference equilibrium and used it as
the initial state of **both** total solutions. The response load then
changed at the first instant, although the incoming MAGE datum did not.
For fixed magnetic metric H and boundary work W, write

.. math::

   H\dot x_k=W_kx_k+f(t),\qquad
   W_0x_{0,\mathrm{eq}}+f(t_0)=0.

Starting the response at :math:`x_{0,\mathrm{eq}}` gives

.. math::

   H\dot x_1(t_0^+)=(W_1-W_0)x_{0,\mathrm{eq}}.

This is a conductance-step experiment. Its magnitude and spatial
structure need not resemble a later MAGE input increment. In particular,
it can change spatial electric compatibility at the open/closed footprint
while retaining the old magnetic state. The original results about that
fast layer describe this experiment, not an intrinsic difficulty of
starting from steady state. A continuous magnetic state does not mean
zero initial derivative after a constitutive law changes.

For the ordinary steady-start experiment, solve instead

.. math::

   W_kx_{k,\mathrm{eq}}+f(t_0)=0\quad\hbox{for each load }k.

Both derivatives then vanish while the first incoming datum is held.
At a later input knot, with the load unchanged,
:math:`H[\dot x_k]=[f]`; the magnetic state is continuous. The initial
correction :math:`x_{1,\mathrm{eq}}-x_{0,\mathrm{eq}}` is generally
nonzero. It is the steady response to the different conductance, not
an arbitrary offset to be removed. Requiring both own-equilibrium
initialization and a zero initial correction would generally impose
incompatible conditions.

``check_mage_reconstruction.py`` now defaults to
``--initialization own-equilibrium``. Use the explicit
``--initialization reference-equilibrium`` for the old switch test.
``check_mage_resolution.py`` inherits the parent's initialization;
unlabelled historical checkpoints retain their known reference-equilibrium
meaning. A requested initialization change reuses the same H, W and f
but solves the appropriate initial states. It does not reassemble,
smooth the input, ramp the load, discard a sample, or change an equation.
The metadata records the choice, and acceptance rejects crossing from
one initialization experiment to the other as if it were a refinement.

The 64/64 graded native replay with own-equilibrium initialization
has initial reference/response rate norms 4.28e-8 and 2.87e-8 sqrt(J)/s,
versus later maxima 7090 and 7095 sqrt(J)/s. The response starts at
4.04e-12 of its later peak: numerical equilibrium roundoff. The old
load-switch rate on these same forms is 4.44e4 sqrt(J)/s, about 6.26
times the later steady-start peak. The two experiments therefore did
not have comparable initial changes. Over the first held interval,
the saved midpoint drift is below 9.26e-12 of each initial magnetic
energy norm. The first input interval is 9.5536 seconds.

The new initial correction has 10.28% of the reference magnetic-energy
norm. No correction is artificially zeroed. These figures check the
finite ODE initialization; independent spatial and physical-energy
audits must still check the states it produces. An algebraically exact
equilibrium alone cannot certify the gap mapping equations.

The original steady-start replay used the invocation below. Its cached
forms predate the boundary-source-order correction in
:ref:`gap-steady-field-refinement`; the current driver requires those
forms to be regenerated rather than silently reused::

   python scripts/tools/check_mage_resolution.py \
     simulation/validation-gap-2026-10-03/native-current24-m6-D64-C64-U192-B1024-polar-assembly.npz \
     --degrees 64 --cap-degree 64 --closed-coordinates sine-graded \
     --energy-order 2048 --work-order 3200 \
     --initialization own-equilibrium \
     --reuse-assembly simulation/validation-gap-2026-10-03/native-D64-C64-sine-startup-matrices.npz \
     --prefix simulation/validation-gap-2026-10-03/native-D64-C64-steady

Full-history checks on the steady-start experiment
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :download:`steady-start footprint audit
<../validation/mage_steady64_history_footprints_2026-10-03.json>`
and its :download:`fixed-budget decision
<../validation/mage_steady64_history_acceptance_2026-10-03.json>`
retain all eleven input knots, midpoints, and both rate sides at
interior knots: 30 samples, 26 tests per width, and both totals plus
their correction. All **4,680 measurements pass**, including t0.
The evolving lower potential has closed/cap degrees 64/64 and the
whole state has 6,052 coordinates. Normal-trace diagnostic cutoffs
1024, 2048, 4096 do not add evolving coordinates; the independent
electric quadrature uses orders 256, 512, 1024.

This is a new experiment. Its lowest-order diagnostic row supplies
the frozen peak-in-time physical-side scales; the audit is explicitly
retrospective, not a preregistered trial or a refinement of the old
load switch. The rules remain 0.1% scaled residual including estimated
uncertainty, and uncertainty at most 0.01% of the frozen scale.
The worst 2-degree total-response residual is 0.005380%, with
0.0005319% estimated uncertainty at that measurement. The worst
5-degree total-response residual is 0.0007183%. No sample, hemisphere,
Fourier phase, or state is dropped.

The :download:`nine-ribbon endpoint audit
<../validation/mage_steady64_endpoints_2026-10-03.json>` includes six
open lines and three closed interhemispheric lines at every saved
sample. For each ribbon and total separately, normalize the vector
E mismatch by the larger peak-in-time norm of the required and mapped
fields. The largest relative mismatch is 0.01383% for the reference
and 0.008730% for the response; initial mismatches are below 0.000036%.
Absolute mismatches are at most 1.59e-8 V/m across the whole history.
The initial ribbon term vanishes to equilibrium roundoff: this is a
direct check of static endpoint compatibility, not a large induction
term cancelling an incompatible initial field.

These are not a full-model pass. The endpoint report retains its
normal-Faraday residuals too; a small mapped E mismatch cannot certify
the curl of E. The direct Newton normal trace at the four original
volume-seed footprints independently checks the actual regional
potential rate instead of trusting a long truncated harmonic series.
At 64/64 it still finds local normal-Faraday defects of a few percent
of the corresponding peak physical-side scale. This remaining spatial
discrepancy is distinct from the now-correct steady initialization.
Keep both the passing finite-area results and these local diagnostics
visible when deciding what the model is currently validated to do.

The :download:`independent full-history energy/work audit
<../validation/mage_steady64_history_work_2026-10-03.json>` passes all
60 total-state samples. It integrates the fields and boundary powers,
not the saved evolution matrices, at potential orders 512/1024/2048,
current-quadrature refinement factors 1/2/3, and boundary orders
512/1024/2048. The largest scaled balance residuals are 3.41e-11 and
3.49e-11, with maximum estimated uncertainties 1.23e-9 and 4.99e-10.
The dimensional reference/response scales are 2.876e9 and 2.862e9 W.
This validates quadrature of the saved degree-128 current-field
reconstruction, **not** its unresolved current-field energy tail.
It cannot replace the independent local Faraday checks.

The :download:`half-step differentiation control
<../validation/mage_steady64_seed_halfstep_2026-10-03.json>` changes
the seed-curl check by at most 5.19e-7 of the frozen local physical-side
scale. The finite-difference step used only by the diagnostic is not
the source of the percent-scale defect. In contrast, the
:download:`boundary-field cutoff control
<../validation/mage_steady64_seed_field512_2026-10-03.json>` changes
that curl by as much as 7.93% when the same table is truncated from
1024 to 512. All states, input, analytic singular tails and source
quadrature are unchanged. This is sensitivity of field evaluation,
not a re-solved convergence result or permission to select whichever
cutoff gives the smallest residual.

The :download:`coarse ribbon integration
<../validation/mage_steady64_endpoints_coarse_2026-10-03.json>` and
:download:`fine endpoint/full-volume audit
<../validation/mage_steady64_endpoints_volume_fine_2026-10-03.json>`
complete the 32/64/128 interval study, all at sixth-order ribbon
quadrature. The larger of the two successive changes in mapped E is
at most 1.73e-7 of each ribbon/total's frozen field scale. All 540
endpoint measurements meet the 0.1% residual and 0.01% uncertainty
rules **with respect to ribbon quadrature alone**. Other field and
state approximation errors remain separate; this is not a complete
mapping acceptance result.

At the four fixed volume probes, normalizing the actual vector
Faraday residual by each probe/total's peak physical-side norm gives
maximum errors 0.2369% and 0.1967% for the two totals. These exceed
the 0.1% equation target. The discrepancy from the independently
transported seed defect is below 1.77e-8 of that scale, and radially
scaled magnetic divergence is below 8.05e-11. The volume calculation
thus confirms that accurate ribbon transport propagates the remaining
seed defect; it does not remove it. Do not normalize initial roundoff
magnetic rates separately to diagnose a supposed large initial change.

The same report also retains the failing Ampere check for the saved
degree-128 harmonic current field. On the closed-region probes its
error can exceed the prescribed current-rate source. The direct
flux-layer reconstruction in :ref:`gap-current-flux-layers` addresses
that known derivative-truncation problem, but has not yet replaced
the field used by this full electric reconstruction and energy
assembly. Combining their separate passing checks would not establish
that one consistent reconstruction passes them all.

Finally, re-solving the **same own-equilibrium experiment** at
closed/cap degrees 128/128 uses 8,548 coordinates, with unchanged
current space, current-field table, upper potential, input and loads.
The cached 128/128 physical forms are used, not an interpolation of
the coarse history. In the finer common magnetic metric, the largest
history differences divided by the coarse history's peak norm are
5.41e-9 (reference) and 6.72e-9 (response). This is a magnetic norm
comparison, not an error bound for spatial derivatives.

The :download:`finer state's direct seed audit
<../validation/mage_steady128_seeds_2026-10-03.json>` uses the same
four points and all 30 samples. Against the frozen 64/64 local scales,
its largest normal-Faraday residual is 7.00%, compared with 6.65%
before refinement. Doubling the lower potential space therefore
does **not** resolve the local defect. The boundary-field sensitivity
above and the independently identified current-field derivative
error must be addressed instead of attributing this plateau to the
initial condition or blindly increasing the potential state again.
This comparison does not establish that current space and all
remaining field approximations are already converged.

.. _gap-steady-field-refinement:

Separating boundary-field error from the steady solution
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Doubling the source quadrature in the
:download:`frozen-history control
<../validation/mage_steady64_seed_source512_2026-10-03.json>` changes
the measured electric curl by at most 1.06e-7 of the original local
physical-side scale. This control refines the analytic toroidal and
sheet-current source integration; it does not rebuild the stored
volume-current coefficients. It does not explain the percent-scale
normal-Faraday residual.

In contrast, the
:download:`degree-2048 boundary-field control
<../validation/mage_steady64_seed_field2048_2026-10-03.json>` reduces
the largest residual from 6.65% to 0.971% of those same frozen scales.
The current coordinates, input, states, source quadrature and analytic
singular profiles are unchanged. The 1024 and 2048 tables agree on
their common coefficients to 7.19e-14 absolute and 3.09e-12 relative
Frobenius norm. This isolates an unresolved field tail, not different
source data or a benefit from adding potential-state coordinates.
The new ``--inner-table`` diagnostic records both the saved and
evaluation tables, and rejects a change of source quadrature,
geometry or current convention. It remains an evaluation-only test.

The subsequent re-solves exposed a separate implementation error:
``check_mage_resolution.py`` used ``current_source_order`` (96 here)
for the analytic boundary terms, although the saved boundary setting
was 256. Independent boundary diagnostics used the declared 256.
The driver now uses ``boundary_source_order`` consistently. Its cached
forms record that order and reject old or mismatched caches instead
of silently reusing them. The older reports above are retained as
historical evidence, not relabelled as corrected re-solves.

The subsequent tooling audit also closes several false-comparison
paths. Endpoint restrictions require matching physical coordinate maps
and energy/work quadratures, not just equal array dimensions and source
hashes. The unused raw energy-array override has been removed: it could
replace the evolved metric after the cache was written. Use energy-only
quadrature reassembly instead. Power uncertainty requires distinct,
increasing refinement levels; footprint acceptance preserves the full
pilot test-width set, state ordering and physical conductance profile.
Input and response Fourier bandlimits remain independent, with enough
longitude samples to integrate their products without aliasing. The
latest 1024/2048 checkpoints satisfy these checks, and their input and
response bandlimits already match. These fixes do not change the
reported native numbers or complete the missing validation gates.

Fresh 1024 and 2048 re-solves use boundary source order 256 in both,
the same 64/64 potential space, the same physical energy matrix, both
own-equilibrium initial states, and the original held input. Each has
6,052 evolved coordinates. The largest magnetic-energy-norm history
differences, divided by the coarse history's peak norm, are 9.66e-9
(reference) and 9.81e-9 (response). Their magnetic energy matrices
are bit-identical. Thus a nearly unchanged magnetic history can still
have a substantially different differentiated boundary trace.
Removing the initial equilibrium before comparing changes gives
1.14e-7 and 1.16e-7; comparing rates against their own peak norms gives
1.04e-7 for both loads. The small history difference is not solely
an artifact of normalizing by a large static background.

Reproduce either re-solve with::

   python scripts/tools/check_mage_resolution.py \
     simulation/validation-gap-2026-10-03/native-current24-m6-D64-C64-U192-B1024-polar-assembly.npz \
     --degrees 64 --cap-degree 64 --closed-coordinates sine-graded \
     --energy-order 2048 --work-order 3200 \
     --initialization own-equilibrium \
     --inner-table simulation/validation-gap-2026-10-03/current24-m6-boundary2048.npz \
     --prefix simulation/validation-gap-2026-10-03/native-D64-C64-steady-B2048-Q256

Omit ``--inner-table`` and use a distinct prefix for the 1024 control.
The :download:`corrected coarse seed audit
<../validation/mage_steady64_B1024_Q256_seeds_2026-10-03.json>` retains
all 30 samples and both total solutions.

The :download:`fine re-solve's endpoint and full-volume audit
<../validation/mage_steady64_B2048_Q256_endpoints_volume_2026-10-03.json>`
uses the same four volume probes, nine endpoint ribbons, all 30
samples, sixth-order ribbon integration, 128 ribbon intervals, and
independent direct Newton evaluation of the lower potential. Against
the original frozen volume physical-side scales, the largest vector
Faraday residuals are **0.063585% and 0.052081%** for reference and
response, down from 0.2369% and 0.1967%. Both are below the 0.1%
residual target; no scale or sample was changed. The disagreement
with the independently transported seed defect is below 2.95e-8 of
that scale and radius-scaled divergence below 7.29e-11.
The worst endpoint electric mismatch remains 0.013811% and 0.008727%.
The worst volume residual occurs 44.57 seconds into the run; at the
initial sample the largest residual is 0.008174% on the same fixed
scale. This is not an anomalously large initial magnetic transient.
The :download:`half-step derivative control
<../validation/mage_steady64_B2048_Q256_seed_halfstep_2026-10-03.json>`
changes the seed curl by less than 7.97e-7 of the coarse local scale.
The remaining discrepancy is not explained by the diagnostic's
finite-difference step.

These observations do not supply a converged boundary-field error
bar: the change between cutoffs still exceeds the uncertainty budget.
The stronger local radial-only seed diagnostic also retains errors
up to 0.917% of its own physical-side scale, despite the smaller full
vector volume residual. Neither diagnostic is discarded. The volume
field in this electric audit still uses the degree-128 current field
and still fails its separate Ampere check. Passing the Faraday
residual target must not be conflated with one common field satisfying
all equations. The direct-layer check below is deliberately separate.

There was also a genuine roundoff defect in the independent direct
current-layer evaluator. Near a source ring,
``chi = 1 + distance_squared/(2*rho*source_rho)`` could round to one
although the distance was positive. The hypergeometric Coulomb kernel
then lost the separation. The near-ring branch now computes complete
elliptic integrals from the complementary parameter, retaining the
distance, and uses the well-conditioned near-ring Legendre recurrence.
The positive hypergeometric branch remains in use farther away.
There is no distance floor, displaced source or changed current.
Independent logarithmic and inverse-power asymptotics test this on
both NumPy and JAX at separations 1e-8 and 1e-12 times the ring radius.

The same flux-layer integral can now evaluate regular points on both
boundary spheres. An independent analytic Poisson solution checks
both Fourier phases and both spheres, using Kelvin images rather
than a boundary harmonic cutoff. The original uniform image-line
quadrature needed 128 points for maximum field error 2.84e-7 in the
unit-amplitude benchmark. The exact substitution t=1-u² now clusters
nodes at the near-boundary endpoint. At 48 image points, the error is
2.80e-7 and the normal field is below 9.24e-10 without being zeroed;
the measured runtime falls from 36.4 to 14.9 seconds for this case.
Increasing the independent flux quadrature from 16 to 32 then reduces
the maximum field error to 1.44e-8. No source displacement, smoothing
or new user option accompanies the quadrature substitution.
This checks regular boundary points, not the
singular one-sided footprint trace or the entire native problem.
The roundoff fix alone does not resolve the native harmonic-tail error.

The :download:`direct-layer audit of the corrected fine history
<../validation/mage_steady64_B2048_Q256_layers_2026-10-03.json>` retains
all 30 rate samples. Its largest Ampere residual at the four fixed
probes is 6.37e-8 of each probe/total's peak physical-side norm, and
radius-scaled divergence is below 4.98e-8 of the peak magnetic-rate
norm. This again resolves the local harmonic current-curl failure
without changing the prescribed current. It is still an independent
magnetic evaluation, not a claim that the layer field has replaced
the magnetic field throughout energy assembly and ribbon induction.

The :download:`independent refined energy/work audit
<../validation/mage_steady64_B2048_Q256_work_2026-10-03.json>` passes
all **60 total-state checks**, with the same 0.1% residual and 0.01%
uncertainty budgets. Potential quadrature orders are 512/1024/2048,
current integration refinement factors 1/2/3, and boundary orders
1024/2048/4096. The work evaluator now uses the separate lower and
upper boundary tables actually used in the solve, reusing preparation
when both paths coincide. Maximum scaled residuals are 1.84e-11 and
1.83e-11; maximum estimated uncertainties are 1.24e-9 and 5.09e-10.
The frozen reference/response scales are 2.876e9 and 2.862e9 W.
As before, this measures the saved finite magnetic reconstruction's
energy balance, not its unresolved current-field tail. The ordinary
curved workflow remains disabled pending the common-field and other
acceptance gates; no tolerance has been relaxed.

.. _gap-common-boundary-field:

One magnetic field at the volume and boundary
----------------------------------------------

The direct current-layer evaluation must recover the same boundary
magnetic trace that supplies the ionospheric and upper-load electric
fields. Interior Ampere and divergence checks alone cannot establish
this: adding an incorrect harmonic field preserves both identities.
The earlier direct-layer audit's small interior residuals therefore
did not validate its Neumann image correction.

The new audit holds the corrected 6,052-coordinate, 64/64 own-equilibrium
history fixed. It evaluates all 30 magnetic-rate samples for both total
solutions at four regular points on each sphere. Their colatitudes are
23, 61, 119 and 157 degrees and longitudes 17, 73, 153 and 291 degrees.
The comparison is the ionospheric tangential magnetic jump at the lower
sphere and the tangential field at the upper sphere. Each point/total's
scale is its saved boundary trace's peak norm over the complete history;
it is unchanged between evaluations. These are rate checks, not a new
state evolution or convergence study of the complete steady magnetic
field. With direct potential evaluation, the lower potential jump is
enforced analytically; this part is a construction check, not independent
evidence of potential-field convergence.

The old image expansion failed this test. At flux order 32 and image
degree 192, the maximum scaled tangential differences were 2.27 and
3.42 at the lower and upper boundaries, respectively. Doubling only
the flux order left differences of 2.04 and 3.37. The source was not
insufficient flux quadrature: source layers can approach either sphere,
and their nearest Kelvin images are then not uniformly separated from
boundary observations. A finite harmonic expansion of these nearest
images can be very inaccurate at the surface while remaining harmonic
in the interior.

The corrected decomposition integrates the two nearest inverted images
directly, including their image-line contributions. It expands only the
remaining images. For outer/inner radius ratio U greater than one, the
same-boundary remainder coefficients gain a factor U^(-2l-1), and the
cross-boundary terms contain U^(-l-1). These are uniformly separated
from the observation shell, unlike the removed nearest-image terms.
This is an exact decomposition before quadrature/truncation, with no
source displacement, fitted boundary correction, current smoothing or
new dynamical state. The independent full Kelvin series remains available
as an evaluation control.

The following are maximum errors divided by the frozen boundary scales
(fractions, not percentages). Sheet order is 192 and image-line order
64 throughout; the hybrid remainder uses degree 64. The Kelvin control
retains 12 reflections, so its reflection tail is not asserted to be zero.

.. list-table:: Same saved history; independent boundary reconstructions
   :header-rows: 1

   * - Reconstruction
     - Lower tangential difference
     - Upper tangential difference
     - Largest unwanted current normal trace
   * - Full Kelvin, flux 32
     - 9.394e-6
     - 1.075e-5
     - 7.397e-8
   * - Nearest Kelvin + remote SH, flux 32
     - 9.392e-6
     - 1.075e-5
     - 5.665e-9
   * - Nearest Kelvin + remote SH, flux 48
     - 7.563e-6
     - 2.212e-6
     - 2.413e-9
   * - Nearest Kelvin + remote SH, flux 64
     - 7.563e-6
     - 6.775e-7
     - 2.577e-8

At flux order 32, the two independent image evaluations differ by at
most 2.42e-7 of the frozen boundary scale. The unwanted normal component
is measured, not overwritten with zero. Its small nonmonotonic changes
under flux refinement are retained; other quadratures are fixed in this
particular control.

The two successive flux increments have maximum scaled norms
7.42e-6 and 1.28e-6 below, and 8.53e-6 and 1.53e-6 above.
Using the larger local increment as the flux-quadrature uncertainty,
all 480 point/sample/total/boundary measurements satisfy both
residual + uncertainty <= 0.001 times the frozen scale and uncertainty
<= 0.0001 times that scale. This is **only a flux-quadrature-qualified
trace check**: sheet quadrature, image-line quadrature, remote harmonic
remainder and saved boundary-table errors are not all independently
bounded by this three-level native run. It does not complete G3.

The original failed results remain in
:download:`flux 32, old all-image SH
<../validation/mage_steady64_common_traces_layers_f32_s192_l192_2026-10-03.json>`
and :download:`flux 64, old all-image SH
<../validation/mage_steady64_common_traces_layers_f64_s192_l192_2026-10-03.json>`.
The corrected evidence is
:download:`full Kelvin
<../validation/mage_steady64_common_traces_layers_f32_s192_i64_2026-10-03.json>`,
:download:`hybrid flux 32
<../validation/mage_steady64_common_traces_hybrid_f32_s192_i64_l64_2026-10-03.json>`,
:download:`hybrid flux 48
<../validation/mage_steady64_common_traces_hybrid_f48_s192_i64_l64_2026-10-03.json>`
and :download:`hybrid flux 64
<../validation/mage_steady64_common_traces_hybrid_f64_s192_i64_l64_2026-10-03.json>`.
Reproduce the last with::

   python scripts/tools/check_mage_gap_history.py \
     simulation/validation-gap-2026-10-03/native-D64-C64-steady-B2048-Q256-D64-assembly.npz \
     --boundary-traces --current-field layers \
     --flux-order 64 --sheet-order 192 --image-order 64 --image-degree 64 \
     --direct-potential-tolerance 1e-8 \
     --output docs/validation/mage_steady64_common_traces_hybrid_f64_s192_i64_l64_2026-10-03.json

Replace ``--image-degree 64`` with ``--kelvin-images`` for the independent
reflection-series control. These controls change evaluation only.

Independent analytic Poisson fields test both boundaries and both real
Fourier phases. Hybrid and Kelvin image fields are also compared directly
at interior and boundary points, and a manufactured ribbon test checks
all three Faraday components and ideality using the hybrid field.
That ribbon test verifies transport from its seed, not satisfaction of
the other endpoint's load. Backend-portable checks run with NumPy and
JAX; the independent volume audits remain explicit CPU calculations.

The saved degree-128 electric/energy reconstruction cannot inherit these
new boundary or Ampere results. The reassembly below addresses that
implementation requirement, not all of the remaining acceptance gates.

.. _gap-common-field-assembly:

Shared current field in energy, boundary work and electric mapping
------------------------------------------------------------------

This subsection records the initial all-direct-field experiment.
Its boundary-evaluation choice is superseded by
:ref:`gap-boundary-trace-energy-correction`. One physical Neumann field
does not require one numerical formula at all spatial locations.

``prepare_current_layer_field`` now supplies a single LinearMap from
the unchanged volume, paired-sheet and grazing coordinates to B.
Both boundary electric laws and ribbon induction use this evaluator.
``current_field_energy`` integrates its full positive Gram,
H_current = integral(B.T B/mu0 dV), including all volume/sheet cross
terms. The current field is divergence-free with zero normal traces
in the exact construction, so its cross energy with a harmonic
potential field vanishes by integration by parts. The existing
potential energy, including the field below the ionosphere, is retained.
Finite-quadrature divergence and boundary errors still need checking;
they are not overwritten with zero or removed by an energy correction.

The experimental regional solver can now rebuild H_current, both
boundary-work forms and incoming forcing, then recompute equilibria
and evolve both total solutions. Its checkpoint records the current
reconstruction and quadratures. Electric, power, startup-energy and
footprint audits inherit that reconstruction rather than silently
using the old harmonic current table. Cached forms must identify the
same current reconstruction. The old harmonic path remains available
as an explicitly labelled comparison, not a compatibility fallback.
These changes do not enable the ordinary curved Simulation workflow.

For an aligned dipole the meridional kernels are independent of
longitude. The common evaluator computes each distinct (theta,r)
pair once and applies the exact sine/cosine rotation for all longitudes.
It retains both real phases, all current coordinates and arbitrary
trailing experiment axes. This is reuse of a Fourier identity, not
angular interpolation or a reduced state space. NumPy/JAX comparisons
check it against separately evaluated volume and sheet fields.
Independent axisymmetric magnetic-energy normalization and a complete
axisymmetric reassembly/replay check also pass. The latter includes
independent boundary-power integration, not only the matrix residual.

The first native common-E control, before the polar panel correction
described below, holds the previous 6,052-state
own-equilibrium history fixed. It checks the original endpoint ribbons
1 and 7 (one upper-terminating and one interhemispheric line), all 30
rate samples, both total solutions and both endpoint normal-Faraday
equations. Direct potential tolerance is 1e-8, the remote image degree
64, and ribbon quadrature is order 4 on 12 angular intervals. Direct
layers have no radial interpolation cells, so their ribbon integration
does not inherit the old Green table's radial panel breaks.

.. list-table:: Frozen history, shared current field for both E laws and ribbons
   :header-rows: 1

   * - Flux / surface / image-line orders
     - Maximum endpoint E mismatch
     - Maximum endpoint normal-Faraday residual
   * - 16 / 96 / 32
     - 0.02368%
     - 0.1980%
   * - 24 / 128 / 48
     - 0.007610%
     - 0.08512%

Electric mismatch is normalized by each endpoint/total's peak required
electric norm in the first evaluation, kept fixed in the second.
Normal-Faraday percentages use each endpoint/total's peak physical-side
norm at that evaluation; they are descriptive, not a frozen-scale
acceptance decision. The change in electric mismatch reaches 0.01804%
of its frozen scale, still above the 0.01% uncertainty budget. Only two
quadrature levels and two ribbons are checked here, so neither a full
uncertainty bound nor the complete endpoint gate passes. Neither check
is a re-solve or evidence for the newly assembled energy's convergence.
The complete results are :download:`first common-E evaluation
<../validation/mage_steady64_common_E_f16_s96_i32_l64_2026-10-03.json>` and
:download:`refined common-E evaluation
<../validation/mage_steady64_common_E_f24_s128_i48_l64_2026-10-03.json>`.

Run the same refined evaluation with the current quadrature using the
following command. Its new output must not overwrite the historical
pre-correction evidence above::

   python scripts/tools/check_mage_gap_history.py \
     simulation/validation-gap-2026-10-03/native-D64-C64-steady-B2048-Q256-D64-assembly.npz \
     --endpoints --endpoint-indices 1 7 --theta-intervals 12 --ribbon-order 4 \
     --current-field layers --flux-order 24 --sheet-order 128 \
     --image-order 48 --image-degree 64 --direct-potential-tolerance 1e-8 \
     --output /private/tmp/mage_steady64_common_E_current_quadrature.json

Polar near-field quadrature and independent energy verification
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

An independent smooth nonaxisymmetric current benchmark exposed a
remaining quadrature error before accepting the common-field assembly.
For the exactly representable current potential beta=sqrt(f) in both
real m=1 phases, the field has an independent analytic Poisson solution.
Direct-layer energy missed that solution's energy by 0.0192% at source
orders 16/80/32, and by 0.0453% at orders 32/96/48. Increasing the flux
and image quadratures was not sufficient. These failures were not
resolved by changing the comparison tolerance.

The source sheet is parameterized by :math:`\mu=\cos\theta` with meridional
curve :math:`y(\mu)=L((1-\mu^2)^{3/2},\mu(1-\mu^2))`. Near the pole, the closest
part of that curve is almost radial. Centering the near-field Gaussian
panels at the observation latitude can then miss the narrow kernel.
The corrected rule selects the closer of the actual source points at
matching latitude and matching radius, restricted to the source
interval. It uses the exact curve speed
:math:`|dy/d\mu|=L\sqrt{1+3\mu^2}` to convert physical distance into the sinh
panel scale. No source is moved and no singularity is softened.

At the polar analytic probe r/a=1.03, theta=8.21034055 degrees, the
32/96/48 field error falls from 0.815% to 4.83e-7%, at unchanged orders.
The two-probe regression at the original 16/80/32 orders passes a
2e-6 relative field tolerance with both NumPy and JAX. The independent
energy regression now passes its original 2e-5 relative tolerance at
those same source orders. It compares different volume quadratures
and an independently evaluated Poisson field, not two contractions
of the same assembled matrix. Cross energy with two constant Cartesian
fields, which are harmonic potential gradients, is also below 2e-5
of the corresponding energy scales. This supports the exact
potential/current orthogonality used in the assembly; it is not a
general error bound for every current coordinate.

The executable checks are
``test_flux_layer_quadrature_resolves_nearly_radial_polar_sheets`` and
``test_common_layer_energy_matches_independent_nonaxisymmetric_poisson_field``
in ``tests/test_current_potential.py``. A complete small axisymmetric
reassembly additionally compares histories, energy, boundary powers,
endpoint reconstruction and magnetic/sheet-current time continuity
against the independent exact toroidal route.

.. _gap-common-field-native-trial:

Full common-field native trial: completed, not accepted
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The entire 6,052-coordinate, eleven-knot own-equilibrium native
experiment has been reassembled with the common evaluator. No state
mode or input sample was removed. The first integration trial uses
flux/surface/image-line orders 12/48/24, remote-image degree 32,
two radial energy panels with four nodes each, angular energy order
32, and lower/upper work orders 128/256. These deliberately coarse
quadratures test the complete route, not practical accuracy. The
corrected assembly and both histories complete in about 30.5 minutes
on the development machine, with the field operators prepared before
evolution.

The :download:`complete re-solve comparison
<../validation/mage_common_field_resolve_comparison_2026-10-03.json>`
uses the corrected coarse magnetic metric for every comparison. It
finds peak history changes of 54.5% and 153% relative to the harmonic
parent, and 8.48% and 19.1% relative to the otherwise identical
pre-polar-correction layer trial. These are magnetic norms, not
fractional changes in energy. The harmonic comparison also changes
quadratures, so it does not isolate one approximation. The large
changes are evidence against declaring these runs interchangeable,
not evidence that the corrected coarse solution is accurate.

The :download:`two-level endpoint check
<../validation/mage_common_field_endpoint_comparison_2026-10-03.json>`
retains both totals and all 30 rate samples on the same open and
closed ribbons as above. At the assembly's own field quadratures,
the largest endpoint E mismatch is 95.0% of the endpoint's peak
required-field norm, and the largest normal-Faraday residual is
104% of its local peak physical-side scale. Evaluating the unchanged
history with orders 24/128/48 and remote degree 64 does not repair
it: the closed-line E mismatch reaches 75.3 times the original frozen
field scale. This is a failed, strongly quadrature-sensitive trajectory,
not a residual just above the acceptance threshold. A finer diagnostic
cannot repair the coarse solve's energy, work, forcing or equilibrium.

An independent boundary comparison locates substantial error before
any ribbon mapping. At four fixed points on each sphere, compare the
common field with the independently integrated harmonic boundary
tables on the same saved rates. At 12/48/24 the largest tangential
differences are 143% on the inner sphere and 73.6% on the outer sphere.
At 24/128/48 they fall to 0.203% and 0.0167%, using unchanged
point/total peak boundary-field scales. The current's unwanted normal
trace also falls from 0.0108% to 0.0000104% on the inner sphere.
The reference tables have their own approximation error: this is a
strong refinement/control result, not certification of either field.
The :download:`coarse trace comparison
<../validation/mage_common_polar_F12_traces_2026-10-03.json>` and
:download:`refined trace comparison
<../validation/mage_common_polar_F24_traces_2026-10-03.json>` retain every
point, sample and total, including signed residuals.

The :download:`flux-only control
<../validation/mage_common_polar_F32_only_traces_2026-10-03.json>`
changes only the flux order from 12 to 32, keeping surface/image-line
orders 48/24 and remote degree 32. The tangential differences fall to
0.201% and 0.0212% at the inner and outer spheres. This isolates severe
flux-integration underresolution in the first trial, rather than
attributing its failure to a larger state space or a different boundary
law. The source has polynomial degree 24, so twelve nodes on an
unsplit source panel were an aggressive integration control, not an
adequacy guarantee. This single-parameter comparison is not itself a
three-level convergence bound, and the remaining normal-field/image
errors still require their separate controls.

The immediate numerical requirement is therefore to qualify the
current-field quadratures, then reassemble the coupled forms and
re-solve. Enlarging the evolving potential space, changing the load,
or judging only the small algebraic evolution residual would not
address this demonstrated field-evaluation error. This evidence does
not settle the accuracy of the remaining energy/work quadratures,
and it does not establish that all later failures must be numerical.

Reproduce the corrected coarse integration trial with::

   python scripts/tools/check_mage_resolution.py \
     simulation/validation-gap-2026-10-03/native-D64-C64-steady-B2048-Q256-D64-assembly.npz \
     --degrees 64 --cap-degree 64 --closed-coordinates sine-graded \
     --energy-order 2048 --work-order 128 --upper-work-order 256 \
     --initialization own-equilibrium --current-field layers \
     --flux-order 12 --sheet-order 48 --image-order 24 --image-degree 32 \
     --current-energy-panels 2 --current-energy-angular 32 --current-energy-radial 4 \
     --prefix /private/tmp/mage-common-field-trial

Run ``check_mage_gap_history.py`` on the resulting ``-D64-assembly.npz``
with ``--endpoints --endpoint-indices 1 7 --theta-intervals 12
--ribbon-order 4 --direct-potential-tolerance 1e-8`` and an output path.
Omitting a current-field override intentionally tests inheritance of
the checkpoint's reconstruction. For the second evaluation, add
``--flux-order 24 --sheet-order 128 --image-order 48 --image-degree 64``.
Use ``--boundary-traces`` instead of endpoint options for the field
comparison. The native checkpoint paths and SHA-256 digests are
retained in the re-solve comparison above; these large local arrays
are not bundled into the automated test suite.

.. _gap-boundary-trace-energy-correction:

Boundary traces and full-space magnetic-energy checks (2026-10-04)
-------------------------------------------------------------------------------

The previous four regular probes did not sample the difficult nodes
actually used to assemble boundary work. On the degree-64 native
trial's sine-graded grid, the nearest lower points lie about
3e-7 degrees from the footprint. At such points the direct
double-layer evaluation develops large meridional and normal errors.
In particular, its normal current field should vanish at both spheres,
but does not. Increasing source integration from 32/80/40 to
40/112/56 (flux/surface/image orders) does not cure the error.
The :download:`first work-node audit
<../validation/mage_common_work_nodes_F32_S80_I40_2026-10-03.json>` and
:download:`refined work-node audit
<../validation/mage_common_work_nodes_F40_S112_I56_2026-10-03.json>`
retain the original four probes plus eight actual work-node latitudes,
all 30 rate samples, and both total solutions. The attempted finer
all-direct native reassembly was stopped before producing a checkpoint.

The correction is a proper boundary trace, not clipping the measured
normal error to zero. ``prepare_current_boundary_field`` evaluates
the analytic toroidal field plus the radial-Green Neumann correction
and its known singular tails. It represents the same source current
and zero-normal boundary problem as the volume integral. Its harmonic
remainder still needs refinement. The new independent smooth-current
test samples the actual junction distances and agrees with an analytic
Poisson solution on both spheres to 2e-11 in the dimensionless test;
both NumPy and JAX pass.

The :download:`three-cutoff trace audit of the earlier history
<../validation/mage_parent_current_traces_2026-10-04.json>` compares
degrees 512, 1024 and 2048 on both total states and their rates.
At the lower sphere, the largest 1024-to-2048 changes are 0.00438%
for B and 0.12966% for B_dot, using each point/total's finest peak
current-field norm over all samples. At the upper sphere they are
0.0000326% and 0.0003984%. These are evaluation-only differences,
not a convergence bound, a claim about weak Faraday residuals, or
permission to discard near-interface points. The same
:download:`audit on the failed coarse trajectory
<../validation/mage_stable_current_traces_2026-10-04.json>` has much
larger lower rate sensitivity. Changing the evaluator cannot repair
that trajectory.

New reassemblies record ``current_boundary_field`` separately from
the volume reconstruction. Electric, work, startup and footprint
audits inherit it explicitly. Historical layer checkpoints without
that key retain their original method; they are not silently changed.
Changing the trace reassembles **both work and incoming forcing**,
because both contain the magnetic boundary test field. With the trace
held fixed, a changed volume quadrature rebuilds only current energy.
The direct volume/boundary comparison remains available independently;
it is not replaced by comparing the stable trace with itself.

A controlled complete re-solve changes only boundary evaluation in
the coarse 6,052-state trial. All eleven input knots, 21 output times,
both equilibria and both total histories are retained. The initial
magnetic-norm discrepancy from the earlier harmonic parent falls
from 54.5%/153% to 0.01370%/0.02195% for reference/response. However,
the complete histories differ by up to 2.39%/2.49%, and **this is still
not an accepted candidate**. Its unchanged coarse energy matrix is
the next independently demonstrated defect. The
:download:`coarse-field endpoint audit
<../validation/mage_stable_traces_F12_endpoints_2026-10-04.json>` and
:download:`refined-field endpoint audit
<../validation/mage_stable_traces_F32_endpoints_2026-10-04.json>`
retain both the upper-terminating and interhemispheric ribbon. They
still fail; a more accurate field evaluation exposes, rather than
repairs, the badly assembled evolution.

There is an independent energy check with no radial stepping. In the
axisymmetric current sector, write

.. math::

   b_\phi=\frac{F(f)}{r\sin\theta},\qquad
   f=\frac{a\sin^2\theta}{r}.

The field-aligned current makes F constant on each connected segment.
Changing variables from r to f integrates the field-line direction
analytically. For the inner-boundary evaluation matrix B_phi,I,

.. math::

   H=\frac{2\pi a^3}{\mu_0}
       \sum_{\mathrm{segments}}\int
       B_{\phi,I}^{\mathsf T} B_{\phi,I}
       \frac{\Delta\cos\theta}{f}\,df.

For a closed line, Delta cos(theta)=2 sqrt(1-f). For either cap it is
sqrt(1-f)-sqrt(1-f/f_c), with f_c=a/R. Rationalizing this difference
removes its polar cancellation algebraically; no epsilon or shifted
point is needed. This one-dimensional positive form retains every
volume/paired/grazing cross term. It evaluates the same magnetic
energy, not a new boundary impedance or inductance model.

The :download:`full axisymmetric operator comparison
<../validation/mage_axisymmetric_energy_operator_2026-10-04.json>`
uses all 76 degree-24 current coordinates. Refining the independent
flux integral from 64 to 128 and 256 nodes changes its generalized
eigenvalues by less than 7e-11. The earlier native metric's relative
energy eigenvalues lie between 0.99996472 and 1.00013227. The coarse
all-direct replacement instead spans approximately 6.83e-12 to 2.63.
Thus some physical combinations have almost no numerically assigned
energy. Inverting this metric can produce very wrong rates despite
an accurate equilibrium, positive Gram, or tiny algebraic residual.
No eigenvalues are removed, clipped or regularized to conceal this.
In particular, the equilibrium equation W*x+f=0 does not contain H,
whereas the time-dependent equation H*xdot=W*x+f does. Agreement at
equilibrium cannot qualify the magnetic storage used in evolution.

This identifies an energy-*quadrature* defect, already present when
the magnetic field is analytic and axisymmetric. Increasing flux-sheet
source accuracy alone cannot fix it; that follow-up reassembly was
also stopped before producing a checkpoint. The regression
``test_native_degree_axisymmetric_energy_matches_flux_integral``
checks the entire represented space against the one-dimensional
formula and retains the insufficient volume quadrature as a negative
control. Low-degree manufactured examples alone were insufficient
qualification for the degree-24 assembly.

Reproduce the boundary-only replacement, without recomputing its
unchanged coarse energy, using the coarse trial's parent and controls
above, adding ``--current-boundary harmonic`` and
``--reuse-assembly <coarse-prefix>-matrices.npz``. The historical
all-direct experiment now needs explicit ``--current-boundary layers``.
Reproduce the trace refinement with::

   python scripts/tools/check_current_boundary.py \
     simulation/validation-gap-2026-10-03/native-D64-C64-steady-B2048-Q256-D64-assembly.npz \
     simulation/validation-gap-2026-10-03/current24-m6-boundary2048.npz \
     --degrees 512 1024 2048 --work-orders 128 256 \
     --output /private/tmp/native-current-traces.json

Finally, the :download:`independent baseline endpoint recheck
<../validation/mage_baseline_stable_traces_F32_endpoints_2026-10-04.json>`
uses the earlier energy/history with the stable boundary traces and
32/80/40 direct volume layers. On ribbons 1 and 7, all 30 rate samples
and both totals, the largest endpoint E mismatch is 0.00678% of each
ribbon/total's peak required E. This passes that *particular* diagnostic.
The largest local normal-Faraday residual is nevertheless 0.8023% of
each endpoint/total's peak physical-side magnitude, above the 0.1%
diagnostic target. These are different equations and neither result
may stand in for the other. No point or time is removed. The baseline
is therefore not relabelled as a fully validated solution.

**Decision:** keep the efficient harmonic/analytic-trace energy route
as the baseline; do not substitute the failed coarse volume Gram or
declare it validated after repairing only its boundary traces.
The remaining qualification must cover energy in the nonaxisymmetric
current space and the complete native observable/uncertainty gates,
not just common low-degree fields. The evidence establishes specific
numerical failures, not that all outstanding continuum or physical
questions have been settled.

.. _gap-current-operator-qualification:

Trace differentiation and complete current-energy qualification (2026-10-04)
----------------------------------------------------------------------------

Normal Faraday is not a test of the endpoint electric mismatch alone.
Freeze the earlier 6,052-coordinate steady-start history, including
all 30 rate samples and both total solutions. At the same endpoints
of ribbons 1 and 7, halving the angular differentiation step barely
changes the largest harmonic-trace residual: 0.802327% becomes
0.802332%. However, truncating that same boundary table from degree
2048 to 1024 increases it to 3.42004%. The
:download:`degree-1024 audit
<../validation/mage_baseline_harmonic_normal_L1024_2026-10-04.json>`,
:download:`degree-2048 half-step audit
<../validation/mage_baseline_harmonic_normal_L2048_h5_2026-10-04.json>`
and :download:`quarter-step/tighter-Newton audit
<../validation/mage_baseline_harmonic_normal_L2048_h25_2026-10-04.json>`
keep all samples. Tightening the Newton relative tolerance from 1e-8
to 1e-10 changes the normal magnetic rate by at most 1.8e-11 of its
endpoint/total peak physical-side scale. It is not the source of the
0.8% discrepancy.

The independent flux-layer evaluator is usable at these regular
endpoints, despite its known failure at the much closer junction
nodes used for boundary work. Compare
:download:`40/112/56 flux/surface/image orders
<../validation/mage_baseline_direct_normal_F40_two_ribbons_2026-10-04.json>`
with :download:`64/160/80 orders
<../validation/mage_baseline_direct_normal_F64_two_ribbons_2026-10-04.json>`.
The largest refined residual plus its measured change is 0.08513%
on the unchanged scale and unchanged trajectory. This diagnoses
the former 0.8% failure primarily as differentiation of an unresolved
harmonic trace. It does not authorize the unstable direct formula at
arbitrarily close interface points, or substitute one boundary law for
another. Both formulas represent the same Neumann current field.

The :download:`first complete nine-ribbon normal audit
<../validation/mage_baseline_direct_normal_F40_2026-10-04.json>`
retains all endpoints and finds a maximum 0.3035%, on the southern
upper-terminating ribbon 5; the near-equatorial closed ribbon 8 also
exceeds 0.1%. The successful two-ribbon result is therefore not
reported as a pass for the complete set. Their finer checks and the
energy-corrected re-solve must remain separate from this frozen result.
The evaluator now applies each boundary law only to its own sphere;
the old eager selection evaluated both expensive reconstructions at
every endpoint. A CPU workflow regression checks the actual point
counts as well as the fields; the numerical reconstruction tests
separately exercise both NumPy and JAX.

Whole-space energy, not just selected histories
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For the same current coordinates, let H0 and H1 be two positive
magnetic-energy matrices. The generalized eigenvalues

.. math::

   H_0 v=\lambda H_1 v

bound the ratio of their magnetic energies in *every* combination
of those coordinates. They are measured, not used to truncate,
regularize or modify the state. The new
``scripts/tools/check_current_energy.py`` integrates the full
volume/paired/grazing Gram and saves the eigenvalues, matrix and
input hashes. ``--degree`` and ``--radial-stride`` isolate angular
and radial truncation while holding the source quadrature fixed.
Neither option changes the number of current states.

The :download:`complete 1,000-coordinate isolation
<../validation/mage_current_energy_isolation_2026-10-04.json>`
separates four changes:

.. list-table:: Earlier energy divided by refined energy
   :header-rows: 1
   :widths: 60 20 20

   * - Only the indicated numerical representation changes
     - Smallest ratio
     - Largest ratio
   * - Energy quadrature: 16/96/6 to 24/160/10
     - 0.99802210
     - 1.00174862
   * - Source quadrature: Green 48 to 64, latitude 96 to 156
     - 0.99998096
     - 1.00002426
   * - Radial Hermite table: 16 to 32 panels, same degree 128/source
     - 0.92972671
     - 1.15106003
   * - Harmonic degree: 128 to 256, same 32 panels/source
     - 0.98946904
     - 1.00000000

The radial change uses every second node of the very same table for
its coarse comparison, so it does not conflate a different source
quadrature with interpolation. The angular-only decrease has the
expected sign: adding orthogonal poloidal harmonics adds positive
energy. The much larger radial discrepancy can have either sign.
Cubic interpolation of S=r^2 B_r/[l(l+1)] preserves divergence
through S'=r B_cf, but does not preserve unresolved radial variation
or its magnetic energy. This is the identified defect; no equation
requires changing. The independent sinusoidal-flux regression checks

.. math::

   H_P\ \propto\ \int_a^R
        \left[(S')^2+\ell(\ell+1)S^2/r^2\right]dr

against the analytic flux. A positive, exactly solenoidal coarse
interpolant fails it; radial refinement converges with both NumPy
and JAX. More quadrature of the coarse interpolant cannot repair it.

The particular native state energy changes much less than the
worst-direction bounds. This is why tests confined to those histories
missed the operator defect. A changed physical energy must nevertheless
be propagated through H*xdot=W*x+f before a new trajectory is accepted.
``check_mage_resolution.py --current-energy-audit <audit.npz>`` now
does that, verifying the exact parent, current coordinates and table
hash. It retains the audited field table in the new checkpoint and
reuses unchanged W and f. It rejects a truncated/decimated evaluation
as a full replacement reconstruction. Tests verify both complete
histories are re-solved, unchanged work/forcing remain identical,
and an audit of a different parent is rejected.

Reproduce the angular/radial isolation from the degree-256, 32-panel
table with::

   python scripts/tools/check_current_energy.py <baseline-assembly.npz> \
     --table <current24-m6-field256.npz> --degree 128 \
     --panels 24 --angular-order 160 --radial-order 10 \
     --output <energy-L128-P32.json>

Add ``--radial-stride 2`` for the matched 16-panel interpolation,
or omit ``--degree`` for the degree-256 comparison. The source table
uses Green order 64 and source-order minimum 128 (156 actual Gaussian
nodes, as required for polynomial exactness at degree 256), with the
same geometry and degree-24, order-6 current coordinates as the baseline. The saved
JSON reports include the exact checkpoint and table hashes.

Re-solved energy refinement
~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :download:`64-panel, degree-256 energy audit
<../validation/mage_current_energy_L256_P64_Q192_2026-10-04.json>`
uses 32/192/12 energy quadrature instead of 24/160/10. Relative to
this form, the 32-panel form's full-space energy ratios range from
0.99073624 to 1.01444915. This is a substantial improvement over
the original radial error, not yet an arbitrarily accurate operator
or a rigorous tail bound. The 64-panel table changes numerical
evaluation nodes, not the 6,052 dynamical coordinates.

Both corrected forms have now been used in complete, separate
native re-solves. The :download:`history comparison
<../validation/mage_current_energy_resolved_histories_2026-10-04.json>`
keeps all native knots, output midpoints and both rate limits. Its
common metric is the finer full potential-plus-current magnetic
energy. Relative to each total's peak magnetic norm, the original
to 64-panel changes are 1.253e-6/1.293e-6 for reference/response
states and 6.879e-5/6.873e-5 for rates. The successive 32-to-64-panel
changes are 2.469e-7/2.548e-7 for states and
1.400e-5/1.399e-5 for rates. The report retains every dimensional
sample difference, not just these maxima. Rates close to zero must
not be read as having the same small *instantaneous relative* error.

Both W matrices, the incoming F and both potential continuation
matrices are verified bit-identical. Only current magnetic storage
changes. Initial states are still each load's own equilibrium and
the complete affine histories are re-solved, not patched afterward.
This demonstrates the native magnetic histories' insensitivity to
the diagnosed energy error; it does not waive the independent local
Faraday tests. The helper can reuse the assembly cache that produced
its parent checkpoint only after checking both provenance and the
actual H/Pu/Pv arrays. The audit's own parent and table hashes remain
mandatory.

Reproduce the finer solve using the paths recorded in the reports::

   python scripts/tools/check_mage_resolution.py <baseline-assembly.npz> \
     --degrees 64 --cap-degree 64 --energy-order 2048 --work-order 3200 \
     --reuse-assembly <baseline-matrices.npz> \
     --current-energy-audit <energy-L256-P64-Q192.npz> \
     --prefix <refined-energy-run>

The :download:`independent endpoint recheck of that re-solved history
<../validation/mage_energy_refined_normal_F64_worst_ribbons_2026-10-04.json>`
uses the same 64/160/80 direct flux-layer quadrature as the
:download:`frozen-baseline comparison
<../validation/mage_baseline_direct_normal_F64_worst_ribbons_2026-10-04.json>`.
On the previously persistent near-equatorial closed ribbon 8, the
largest residual falls from 0.26246% to 0.00422%, across both
endpoints, both totals and every saved rate sample. This isolates
magnetic storage, not a changed boundary field, input, trial space
or physical law.

The :download:`complete energy-refined endpoint summary
<../validation/mage_energy_refined_endpoint_summary_2026-10-04.json>`
now covers all nine original ribbons, both endpoints, all 30 rate
samples and both total histories. Every raw normal-Faraday residual
is below the unchanged 0.1% target; the largest is 0.03625%, on cap
ribbon 5. The summary retains the component fields, dimensional
residuals, original normalization and source-report hashes, rather
than just a pass flag.

The :download:`independent finer cap-ribbon check
<../validation/mage_energy_refined_normal_F96_cap_2026-10-04.json>`
increases flux/surface/image quadrature from 64/160/80 to 96/224/112,
holding the trajectory, angular differentiation step, remote-image
degree and Newton tolerance fixed. Its largest refined residual
plus the measured change is 0.07388%, still below 0.1%. The cap
result is therefore not merely a small residual at one quadrature
order. This measured change is a numerical uncertainty estimate,
not a rigorous bound on the uncomputed quadrature tail.

This closes the two identified numerical diagnoses on the tested
native histories. It does not complete G3 or authorize a workflow
release: not every ribbon has its own finer uncertainty check on
the corrected history, and the full-space energy refinement still
has the 1.44% extreme-direction change reported above. Volume,
interface, observable and complete load/input/workflow gates retain
their separate acceptance requirements. The summary explicitly
records that the full uncertainty gate has not passed.

.. _gap-corrected-history-acceptance:

Frozen-scale checks on the corrected history (2026-10-04)
---------------------------------------------------------

The following checks all use the 6,052-coordinate, degree-256,
64-radial-panel energy-corrected native checkpoint described above.
They do not change its solution or count passing checks from other
histories as passing evidence for this one.

Footprint weak Faraday
~~~~~~~~~~~~~~~~~~~~~~

The :download:`complete footprint recheck
<../validation/mage_energy_refined_footprints_2026-10-04.json>`
uses normal degrees 1024/2048/4096 and quadrature orders 256/512/1024,
at both 2- and 5-degree widths. The
:download:`frozen-scale acceptance result
<../validation/mage_energy_refined_footprint_acceptance_2026-10-04.json>`
uses the original steady-start pilot, not a new scale for each
resolution. All 4,680 measurements pass both residual and uncertainty
conditions: both totals and their difference, both hemispheres, all
Fourier phases and all 30 samples including the initial state and
both rate sides at input knots. The largest total-field residual is
0.000268% on the 2-degree band and 0.0000292% on the 5-degree band.
This is qualification of these fixed tests against normal-cutoff and
test-quadrature refinement, not the whole G3 gate. Current-field tails,
off-interface volume checks and other measurement families remain
separate.

Independent physical energy and work
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :download:`complete corrected-history work audit
<../validation/mage_energy_refined_work_incremental_2026-10-04.json>`
integrates actual magnetic fields and the separate Pedersen, Hall,
upper-load and incoming-drive powers. It does not read H or W.
All 60 measurements (30 samples for each total) pass the existing
residual and uncertainty conditions. Pedersen and upper-load work
are nonnegative throughout; the maximum absolute Hall work is
1.86e-8 W, negligible relative to the physical powers.

The independent quadrature paths are potential orders 512/1024/2048,
current rules (panels/angular/radial) 32/192/12, 40/240/15 and
48/288/18, and boundary orders 1024/2048/4096. The frozen power scales
are 2.876e9 W and 2.862e9 W for reference and response. Maximum
scaled balance residuals are below 2.673e-11; the largest residual
plus summed quadrature uncertainty is 1.254e-9 of its scale.
These are dimensionless fractions, not percentages or a claim of
equally precise physical prediction.

This establishes power balance for the saved finite reconstruction
and these native histories. It does not replace the full-space
current-energy tail check, surface/volume Faraday, or the other
load cases. The :download:`current checks summary
<../validation/mage_corrected_history_checks_2026-10-04.json>` keeps
their statuses separate and records the source-report hashes.

Local endpoint uncertainty
~~~~~~~~~~~~~~~~~~~~~~~~~~

The new ``scripts/tools/check_endpoint_acceptance.py`` compares three
levels for each independently varied evaluation control. It freezes
the pilot scale, retains both totals and their correction, measures
each physical side before summing errors, and requires different
refinement paths to end at the same evaluation. Tests reject a
different trajectory, different probes, missing increments and
cancelling physical-side errors. A zero scale requires a separately
declared absolute budget; it is not replaced by an epsilon.

The :download:`cap flux-order decision
<../validation/mage_energy_refined_cap_flux_acceptance_2026-10-04.json>`
holds surface/image orders at 224/112 and the angular differentiation
step at 2.5e-5 radians, varying only flux order 96/128/160. The final
largest raw residual is 0.02737%; the measured uncertainty is 0.04599%.
Although their pointwise sum remains below 0.1%, the uncertainty
exceeds its separate 0.01% allowance. This is an **inconclusive**
local test, not evidence that the physical residual exceeds 0.1%.
The original quadrature results and this nonmonotone refinement are
retained rather than selecting the smallest residual.

Almost all of the 96-to-128 change lies in the differentiated electric
term (0.03736%); the magnetic-rate change is 0.00003833%. Independent
step refinement is therefore needed to distinguish differentiation
of quadrature noise from a remaining field or model discrepancy.
An analytic short-angular-scale electric field now verifies the
fourth-order stencil itself for frequencies 64 and 256 with both
NumPy and JAX. This does not establish the native field's accuracy.

The :download:`native step-refinement result
<../validation/mage_energy_refined_cap_step_acceptance_2026-10-04.json>`
then holds flux/surface/image orders at 128/224/112 and varies only
the differentiation step through 1e-3, 5e-4 and 2.5e-4 radians. All
named measurements pass **for this control**: the maximum residual
is 0.004901%, the estimated step uncertainty is 0.002055%, and their
largest pointwise sum is 0.006819%. The scale is still frozen from
the earlier 64-order, 2.5e-5-step pilot. A smaller derivative step
was amplifying field-evaluation noise; it was not a finer simulation
or a physical timescale. This does not qualify flux, surface or image
quadrature at the new step automatically. Their estimates must be
made at a common final evaluation before being summed.

The :download:`combined step/flux decision
<../validation/mage_energy_refined_cap_combined_acceptance_2026-10-04.json>`
adds the independent 64/96/128 flux-order path at the final 2.5e-4
step. Surface/image orders remain 224/112 throughout. The largest
summed uncertainty is 0.01792%, and residual plus uncertainty is
0.02271%. Thus 150 of the 180 measurements pass, but the full set
does not: the separate 0.01% uncertainty allowance is exceeded.
This remains an inconclusive diagnostic, not a resolved violation
of the 0.1% equation budget. The remaining uncertainty comes mainly
from flux-layer differentiation; the passing step-only result must
not be substituted for this combined decision. Surface/image
quadrature and the other ribbons are not qualified by this result.

The volume diagnostic now permits independently selected harmonic or
flux-layer boundary and volume evaluations in either combination.
They approximate the same Neumann problem; agreement is a required
check, not implied by sharing a name. No evaluation override changes
the saved energy or evolution. The fully direct nested ribbon run
was interrupted for computational cost and remains explicitly
incomplete; it is not passing evidence.

Independent current-energy quadrature factors may now be fractional,
with the actual integer panel/angular/radial orders saved. Repeated
rounded rules are rejected: they cannot establish zero uncertainty.
This permits practical three-level checks without multiplying all
three dimensions by large integers. The physical integral and the
error budgets are unchanged.

Volume equations on the same corrected history
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :download:`completed full-history harmonic volume audit
<../validation/mage_energy_refined_volume_L256_B2048_T96_2026-10-04.json>`
uses all 30 rate samples and both totals at the four original regular
probes. It retains the saved degree-256 volume field, degree-2048
lower boundary trace, 96 angular ribbon intervals, six quadrature
nodes per interval and a 2.5e-5 differentiation step. The probes have
colatitudes 25/75/100/155 degrees and radii 7200/7800/8600/7600 km.
No coefficients or evolution operators are changed for this check.

The largest vector Faraday residual is 0.00953% of that probe and
total's peak physical-side magnitude over the history. Its difference
from the transported seed defect is below 6.89e-8 of the same scale;
radius-scaled magnetic divergence is below 3.64e-10. These are raw
descriptive measurements, not a completed uncertainty-qualified gate.
In particular, accurate transport of the seed defect does not remove it.

Ampere's law is a separate obligation. Differentiating the same magnetic
field and comparing with the prescribed aligned current gives:

.. list-table:: Peak local curl(b_dot) minus mu0*j_dot
   :header-rows: 1

   * - Colatitude
     - Reference / response, relative to peak physical side
     - Largest absolute residual, T/(s*m)
   * - 25 degrees
     - 0.0431% / 0.0430%
     - 2.153e-19
   * - 75 degrees
     - 67.6% / 97.9%
     - 1.951e-19
   * - 100 degrees
     - 87.7% / 88.3%
     - 2.066e-19
   * - 155 degrees
     - 0.0195% / 0.0195%
     - 1.150e-19

The scale is the larger of the time-peak magnitudes of curl(b_dot)
and mu0*j_dot at each probe and total, not an instantaneous near-zero
denominator. The weak-current probes have physical-side scales of
roughly 2--3e-19 T/(s*m); the similar absolute derivative errors are
therefore substantial locally. Normalizing them by the stronger cap
currents would hide this defect. No new acceptance budget is inferred
from these descriptive local ratios.

Earlier controlled experiments established current-field derivative
truncation as a cause of this behavior; see
:ref:`gap-current-curl-spectrum`. They do not independently qualify
this corrected history. The present result requires a separately
converged current-field derivative check and common volume/boundary
reconstruction before release. Neither small Faraday residuals nor
the passing energy balance implies that Ampere's law is resolved.
It does not by itself establish a contradiction in the continuum
equations or justify an additional physical state.

The mixed harmonic-volume/direct-boundary ribbon run was also
interrupted for cost, as was the fully direct nested run. Both reports
retain ``completed: false``. Neither substitutes for a qualified
common-field volume test. The subsequent check below completes the
local current-field derivative comparison on this corrected history.
Endpoint uncertainty and a qualified common volume/boundary reconstruction
remain separate obligations before broadening the load cases or enabling
the ordinary workflow.

.. _gap-dynamic-convergence:

Same-history magnetic convergence and actual dynamic re-solves
----------------------------------------------------------------

This check uses the corrected degree-64/64 native candidate above,
with 11 input knots, 21 saved times and all 30 rate-side samples.
Both fixed loads start at their own equilibria. The current coordinates,
boundary laws, forcing and physical assumptions are unchanged.

What is being compared
~~~~~~~~~~~~~~~~~~~~~~

For this fixed background and geometry, differentiating
``curl(b) = mu0*j`` in time gives ``curl(b_dot) = mu0*j_dot``.
The magnetic field is evaluated and spatially differentiated; the
right side is independently evaluated as the unprojected aligned
current rate, including the grazing-mode volume current. Potential
fields have independently measured zero curl. Off-sheet probes do not
include the distributional current of an ideal sheet. The two source
evaluations agree to roundoff; neither the measured curl nor a truncated
projection of the source is substituted for the physical right side.

A truncated harmonic magnetic field need not satisfy the pointwise
identity with an *untruncated* current exactly. Their difference is a
valid continuum convergence diagnostic, not an algebraic identity of
the finite harmonic representation. The following direct integral
resolves that difference without enlarging the dynamical current space.

Magnetic rates are taken from the ODE, not finite differences of output
frames. At an interior input knot both rate sides are retained, with
the forcing jump applied to the same continuous magnetic state. The
last endpoint uses the final interval's left-hand forcing. Reference
and response totals are always checked separately.

Direct current-field convergence
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The existing direct flux-layer integral is evaluated on the unchanged
history at flux orders 16, 32 and 48, with sheet order 160 and image
order 64. The derivative step is 1e-4 radians. Each probe/load scale is
frozen from the original pilot: peak-in-time ``norm(mu0*j_dot)`` for
Ampere and peak-in-time ``norm(b_dot)`` for field changes. These are
local scales, not a scale borrowed from the stronger cap currents.
Unlike the preceding harmonic table, the Ampere denominator here is
the source alone, rather than the larger of the two physical sides.

.. list-table:: Worst measurements over four probes, 30 samples and both totals
   :header-rows: 1

   * - Flux order
     - Ampere residual, percent of frozen local source
     - Successive magnetic-rate change, fraction of frozen field
   * - 16
     - 1.1814e-4%
     - --
   * - 32
     - 3.7120e-7%
     - 6.5802e-6
   * - 48
     - 3.1553e-7%
     - 2.4530e-10

Halving the differentiation step at order 32 gives 7.1057e-7%,
consistent with a differentiation/quadrature floor rather than further
monotone convergence. The largest source-scaled divergence at orders
32/48 is below 7.46e-9. The large local Ampere discrepancy of the
harmonic evaluator is therefore resolved for these probes and histories.
This evaluation does not replace or relabel the saved energy assembly.

Dynamic state-space convergence
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The complete native histories were independently re-solved with closed
potential degrees 32, 48 and 64. Both cap spaces remain at degree 64;
the current and upper spaces, audited current energy, native input
arrays and boundary-work forms are held fixed. The cache now permits
exact reuse of an audited parent's physical forms while preserving
their provenance; arbitrary unverified cache replacement remains rejected.
This is not just reevaluation of one saved trajectory.

Actual endpoint electric fields and normal magnetic rates were sampled
at all nine ribbons and all 30 rate sides. Scales are fixed using the
coarse run at each endpoint/load. The transient check subtracts each
run's own initial electric field and divides by the coarse run's peak
transient, so a large steady field cannot hide dynamic discrepancies.

.. list-table:: Maximum successive changes, dimensionless fractions
   :header-rows: 1

   * - Closed degree change
     - Total E
     - E(t) minus E(0), transient scale
     - Normal magnetic rate
   * - 32 to 48
     - 9.3628e-8
     - 6.4343e-8
     - 3.8507e-7
   * - 48 to 64
     - 1.5209e-8
     - 5.7417e-8
     - 2.4658e-7

The native input arrays are checked for exact equality across these
re-solves. At every saved rate side, the relative difference between
the stored rate and an independent ``A*x + f`` evaluation is below
3.58e-10. This checks correct dynamic time matching; it is not an
independent temporal convergence theorem. The results establish
insensitivity to this closed-space refinement, not to all current,
cap, quadrature or input-resolution choices.

Boundary comparison remains distinct
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The finite solve uses the stable harmonic/analytic-tail Neumann
boundary trace. Replacing it with the direct volume integral evaluated
on the sphere tests a second approximation of the same continuum
field, not exactly the boundary law used by that finite solve. Both
comparisons are useful, but their errors must not be conflated.
The direct boundary quadrature is still sensitive to differentiation.
Consequently, the small local Ampere error above is not evidence that
every endpoint or mapped electric field now passes.

In particular, differentiating the saved degree-2048 stable boundary
trace gives a worst raw normal-Faraday residual of 0.13246%, 0.13246%
and 0.13233% at fourth-order steps 1e-4, 5e-5 and 2.5e-5 radians.
The maximum is the southern endpoint of closed ribbon 7 in the response
total. Here the scale is the larger time-peak magnitude of the two
physical sides at that endpoint/load. Halving the step does not remove
this discrepancy. A converged closed-space trajectory can therefore
still have an unresolved boundary-field representation error. The
direct-boundary cap results below must not be presented as a fix for
this different, closed-endpoint discrepancy.

An additional controlled check isolates that closed-endpoint error.
On the independently re-solved degree-64 history, truncating only the
same lower boundary current-field table to degrees 512/1024/2048 gives
3.2131%, 0.69017% and 0.13247% respectively. This uses the new eighth-order
stencil at 5e-5 radians, all 30 rate samples, both totals and fixed local
scales from the degree-2048 pilot. Neither the state space nor source
quadrature changes. Thus the error decreases strongly with boundary-field
resolution while being insensitive to differentiation-step halving.
The :download:`boundary-cutoff acceptance calculation
<../validation/mage_dynamic_closed64_cutoff_acceptance_2026-10-04.json>`
still fails: the final residual exceeds 0.1%, and the coarse-to-fine
changes do not yet establish the required small uncertainty. This is
positive representation-convergence evidence, not a completed fix or
permission to substitute the direct-boundary result for this measurement.

The surface-curl diagnostic now uses an eighth-order central stencil
instead of a fourth-order one, allowing a wider differentiation step
without losing resolved angular scales. Independent analytic modes at
angular frequencies 256 and 512 test its truncation order on NumPy and
JAX. This changes only the diagnostic, not the governing operators,
evolution, boundary load or acceptance thresholds. Volume derivatives
remain fourth order. Reports record both orders explicitly.

For the previously difficult southern cap ribbon (index 5), the new
eighth-order diagnostic at a 0.001-radian step gives the following
direct-boundary results, keeping sheet/image orders at 224/112 and
the original pilot's endpoint/load scales:

.. list-table:: Direct boundary flux-quadrature refinement, all 30 rate samples
   :header-rows: 1

   * - Flux order
     - Maximum normal-Faraday residual
     - Successive physical-side change estimate
   * - 32
     - 0.062725%
     - --
   * - 48
     - 0.016899%
     - 0.045827%
   * - 64
     - 0.009105%
     - 0.007795%

The :download:`unchanged acceptance calculation
<../validation/mage_corrected_cap_D8_flux_acceptance_2026-10-04.json>`
also retains the correction and takes the larger of the two increments
for each physical side before summing. Its residual-plus-uncertainty is
0.05494%, below the 0.1% residual budget, but its 0.04583% uncertainty
exceeds the separate 0.01% allowance. Thus it remains **unqualified**.
The decreasing sequence is evidence of quadrature convergence, not a
completed step/image/sheet uncertainty study or a pass for all endpoints.
It does not resolve the common-field requirement by changing evaluators.

Reproducibility and release decision
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :download:`signed-measurement comparison and source hashes
<../validation/mage_dynamic_convergence_2026-10-04.json>` records both
families. Individual audits are retained in ``docs/validation`` and
the re-solved checkpoints in ``simulation/validation-gap-2026-10-03``.
Reproduce the magnetic audits with ``check_mage_gap_history.py`` using
``--magnetic-only --current-field layers --current-boundary harmonic``
and ``--flux-order 16``, ``32`` or ``48``. The remaining controls are
``--sheet-order 160 --image-order 64 --image-degree 64`` and
``--derivative-step 0.0001 --direct-potential-tolerance 1e-10``.

Re-solve the closed-space ladder with ``check_mage_resolution.py``,
``--degrees 32 48 64 --cap-degree 64 --closed-coordinates sine-graded``
and ``--energy-order 2048 --work-order 3200``, using the saved parent's
matching ``--reuse-assembly`` matrix file. Evaluate each resulting
checkpoint with ``--endpoint-normals --current-field harmonic`` and
``--current-boundary harmonic --derivative-step 0.00005
--direct-potential-tolerance 1e-10``. ``check_mage_convergence.py``
compares the reports, verifies identical input arrays and checks the
rate-side residuals.

**Decision:** the local magnetic comparison has converged, and the
reported dynamic observables converge under closed-space refinement.
Full common-field/boundary qualification and all release gates have
not passed; the ordinary curved workflow remains disabled. No
smoothing, fitted correction, deleted current mode or new physical
state was used to obtain these results.

.. _gap-boundary-integral-check:

Boundary Faraday without differentiating the field
--------------------------------------------------

This check addresses circular validation explicitly. Ampere's law on
``M*x_dot`` versus ``J*x_dot`` tests the magnetic reconstruction, not
an independent dynamical prediction. Likewise, inserting ``x_dot=A*x+f``
back into that same equation only checks assembly, storage and time
bookkeeping. The boundary test below instead evaluates the physical
boundary law and the magnetic field on separate quadratures:

.. math::

   \int_S \dot b_r\,dS + \oint_{\partial S} \mathbf E_t\cdot d\mathbf l = 0,
   \qquad
   \int_S [b_r(t)-b_r(t_0)]\,dS
   + \oint_{\partial S}\!\left(\int_{t_0}^{t}\mathbf E_t\,dt'\right)
     \cdot d\mathbf l = 0.

The magnetic side comes from the potential state and the Neumann
current field, not from curl(E). E comes from the sheet resistance law
or upper impedance law, not from ribbon transport. For these runs the
current boundary trace is the saved harmonic/analytic-tail evaluation,
whose normal component is zero. The potential field is evaluated by
the direct regional Newton layer plus its smooth harmonic images.
Neither a spatial derivative of E nor a finite difference in time
enters this comparison.

Fixed patches and quadrature
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The two patches are centred at the northern and southern ionospheric
endpoints of closed ribbon 7, each with 0.5-degree half-width in both
theta and phi. They do not cross a footprint. All 30 rate-side samples
and both total solutions are retained. Latitude quadrature orders
12/24/48 and fixed longitude order 8 give the following maximum
residuals, on local scales frozen from the first quadrature:

.. list-table:: Flux/circulation residuals on unchanged boundary patches
   :header-rows: 1

   * - Latitude quadrature
     - Full-history instantaneous balance
     - Driven-interval integrated balance
   * - 12
     - 0.006954920%
     - 0.006092142%
   * - 24
     - 0.006954911%
     - 0.006092136%
   * - 48
     - 0.006954909%
     - 0.006092121%

The conservative sum of separately measured physical-side changes is
at most 8.26e-8% and 5.15e-8% respectively. These tiny changes qualify
this patch quadrature, not the current-field cutoff or the whole model.
Keeping order 24 fixed while changing only the current boundary-field
cutoff 512/1024/2048 gives 0.69973%, 0.034615% and 0.006955% on the
same frozen scales. Thus finite-area averaging reduces, but does not
magically eliminate, the representation error. It is not an excuse to
relabel the separate pointwise failure as passing.

Direct-field pointwise control
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

On exactly the same degree-64 dynamic history and endpoint pair,
the direct current field removes the boundary harmonic cutoff.
Flux orders 16/32/48, fixed sheet/image orders 224/112, image degree
64 and an eighth-order angular step of 0.001 radians give:

.. list-table:: Pointwise normal Faraday, both endpoints and all rate samples
   :header-rows: 1

   * - Flux order
     - Worst residual on the unchanged pilot scales
     - Successive physical-side change
   * - 16
     - 0.00621863%
     - --
   * - 32
     - 0.00146138%
     - 0.00539101%
   * - 48
     - 0.00146190%
     - 0.000018811%

The :download:`unchanged endpoint acceptance calculation
<../validation/mage_closed7_direct_flux_acceptance_2026-10-04.json>`
passes all 180 measurements (reference, response and correction).
The worst residual-plus-estimated-uncertainty is 0.006202%; the
uncertainty itself is 0.005392%. Both satisfy the pre-existing 0.1%
and 0.01% limits. This qualifies **flux quadrature at these endpoints**;
it does not independently qualify the fixed sheet/image quadratures
or all boundary regions. The saved magnetic energy and evolution
operators are unchanged, so this is a consistency check on their
solution with an independently evaluated continuum boundary field,
not a relabelling or replacement of the saved assembly.

An independent :download:`half-step check at flux order 32
<../validation/mage_closed7_direct_F32_halfstep_2026-10-04.json>`
gives a 0.00146144% residual at 0.0005 radians. The sum of the changes
of the two physical sides is below 7.36e-8% of the fixed scales. This
supports the differentiation accuracy separately; it is a two-level
control, not a claimed three-level qualification of every setting.

Dynamic interval and small changes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The second input interval starts at 64810.01267381801 seconds on the
native simulation clock. Its initial state is the checkpoint's state
at that knot, with the new held forcing. It is not restarted in a new
equilibrium. Exact affine replay saves magnetic changes and time
integrals at offsets 0, 1e-6, 0.01, 1, 5 and 10 seconds. The two
auxiliary exponential columns compute these quantities without
inverting A or subtracting nearly equal magnetic states.

The first report freezes a peak flux-rate scale at each endpoint/load.
An integrated window uses that rate multiplied by its duration. The
zero-duration magnetic change and electric integral must both be
exactly zero. No nonzero sample is excluded and no denominator floor
is introduced. This scale measures error relative to the resolved
history, not relative accuracy of an arbitrarily small transient.

Immediately after the forcing update, the lower magnetic change is
approximately quadratic in time while a small residual circulation
from the finite steady-state representation is linear in time. The
retained residual divided by duration is about 1.0--1.3e-6 V at these
patches. Dividing instead by the tiny magnetic change gives order-one
relative errors at a microsecond. That does not vanish by choosing a
different normalization; the signed dimensional measurements remain
in the report. It is the numerical boundary defect already present
near equilibrium, not evidence of a magnetic state jump.

A second replay includes the exact saved midpoint and next input knot.
The independently replayed states agree with the original evolution
to 8.98e-10 relative to the magnetic-energy norm of the state change.
This confirms implementation/time matching for that interval, not the
validity of the continuum equations by itself.

Evidence and limits
~~~~~~~~~~~~~~~~~~~

The :download:`boundary comparison with source hashes
<../validation/mage_boundary_induction_comparison_2026-10-04.json>`
contains both flux terms, residuals and fixed scales. The
:download:`native-clock replay comparison
<../validation/mage_interval1_replay_clock_2026-10-04.json>` separately
records the temporal check.

Reproduce the patch checks with ``check_mage_gap_history.py`` using
``--endpoint-loop-orders 12 24 48 --endpoint-indices 7`` and the same
degree-64 history and field controls in the preceding section.
``check_mage_startup.py --interval-index 1 --offsets 0 0.000001 0.01 1 5 10``
produces the non-initial replay. Pass its NPZ to the patch audit with
``--startup-integrals``. ``check_mage_convergence.py --boundary-patches``
compares the completed reports, using the instantaneous report first.

Independent numerical/analytic tests cover radial trajectories,
impedance passivity and driven ideality, nonaxisymmetric ribbon
identities, time-sided forcing, and the new diagnostic's ability to
retain deliberately incompatible fields. The 29 symbolic tests also
pass, including coupled poloidal/current histories and the identity
that transports a seed Faraday defect along a field line. This is
substantive consistency evidence for the selected equations, not a
proof for every nonsmooth solution or a completed native release.
No physical equation, load, state space, smoothing or acceptance
threshold was changed for these checks.

.. _gap-common-field-refinement:

Common-field reconstruction controls (2026-10-04)
-------------------------------------------------

This study uses the exact degree-64 assembly checkpoint from
:ref:`gap-dynamic-convergence`, not the nearly identical earlier
energy-corrected history. Its 6052 magnetic coordinates, native fit,
two own-equilibrium initializations and evolution operators are fixed.
All 30 rate-side samples and both total solutions are retained at four
fixed interior probes; the combined reports also retain all nine
endpoint ribbons and four trace probes on each sphere.

The volume current field uses direct source layers. The electric laws
use the saved harmonic boundary field with its analytic singular tails.
These approximate the same Neumann field; their boundary discrepancy
is measured rather than set to zero. Using direct source quadrature at
every boundary sample proved unnecessarily expensive for this survey.
The stopped all-direct reports remain marked incomplete and are not
acceptance evidence. In particular, equality of two calls to the same
direct evaluator would not establish independent trace convergence.

The diagnostic previously selected harmonic tables for its trace
comparison even when the electric law used direct layers. That reporting
error is fixed: the comparison now uses the actual selected boundary
evaluator, and identifies shared evaluations as construction checks.
The full magnetic decomposition is evaluated once per trace set; neither
the potential part nor the current-normal part is recovered by subtracting
two separately evaluated large fields.

The saved volume quantities now include the reconstructed E and its
parallel component as well as both sides of Faraday and Ampere,
divergence, and the transported seed defect. The comparison script
freezes separate physical scales for every probe and total. It sums
the larger final two increments of each physical side independently;
neither cancellation between sides nor subtraction of the two total
solutions may hide an unresolved quantity. Increment estimates are
not infinite-tail bounds.

Reproduce a combined report from the repository root with::

   python -m scripts.tools.check_mage_gap_history \
     simulation/validation-gap-2026-10-03/native-dynamic-convergence-2026-10-04-D64-assembly.npz \
     --volume --endpoints --boundary-traces \
     --current-field layers --current-boundary harmonic \
     --flux-order 16 --sheet-order 80 --image-order 40 --image-degree 64 \
     --theta-intervals 12 --ribbon-order 4 --derivative-step 0.001 \
     --direct-potential-tolerance 1e-10 \
     --output docs/validation/mage_reconstruction_F16_S80_I40_T12_2026-10-04.json

Repeat with flux orders 32 and 48 and corresponding output names. The
independent ribbon-control reports instead keep flux order 16 and use
6, 12 and 24 angular intervals; the additional 6/24 reports request
``--volume`` only. Comparing completed volume reports does not require
repeating their unchanged boundary diagnostics. Pass each three-level
sequence to ``check_mage_convergence.py --volume``. Its comparisons save
the source-report hashes and never mark the full model accepted.

These are two separate one-control studies, not a combined final
uncertainty budget: their finest evaluations differ. Sheet/image
quadrature, the spatial derivative step, boundary-field cutoffs and
state-space refinements retain their separate qualification requirements.

Current-field and trace refinement
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :download:`completed flux-order comparison
<../validation/mage_reconstruction_flux_convergence_2026-10-04.json>`
retains the same 12-interval ribbon rule. Percentages below are worst
probe/time/total residuals on frozen first-level physical scales, not
instantaneous relative errors at a nearly zero rate.

.. list-table:: Independent current-field controls
   :header-rows: 1

   * - Flux order
     - Volume Ampere residual
     - Scaled volume divergence
     - Lower magnetic-trace discrepancy
     - Upper magnetic-trace discrepancy
   * - 16
     - 0.00011808%
     - 0.00125975%
     - 0.0140276%
     - 0.0160247%
   * - 32
     - 0.00003567%
     - 0.00000314%
     - 0.0009348%
     - 0.0011161%
   * - 48
     - 0.00003570%
     - 0.00000319%
     - 0.0003126%
     - 0.0002226%

Ampere and divergence satisfy the residual and estimated uncertainty
criteria **for this control**. Their uncertainties are 0.00011814% and
0.00126289%, respectively. This does not qualify the fixed spatial
derivative step or every quadrature in the source-layer field.

The worst volume Faraday residual instead stays near 0.300% throughout
the flux refinement, while its flux-order uncertainty is 0.004796%.
The unchanged coarse ribbon rule therefore still fails Faraday. The
separate angular refinement below addresses that integration error;
increasing magnetic-field quadrature alone does not repair it.

Across the same three reports, the other-endpoint electric mismatch
is 0.0161518%, 0.0161755% and 0.0161752%. These are small residuals,
not a qualification of endpoint ribbon quadrature. The boundary-normal
check still reaches **0.111631%** at the southern endpoint of closed
ribbon 7 (theta 113.60129 degrees, phi 157 degrees, r=6500 km), in
the total response at native time 64875.0213897 s. Its two terms are
7.57772115e-13 and -7.59756217e-13 T/s, on a fixed local peak scale
1.77737480e-12 T/s. The same harmonic boundary evaluator is used by
the electric law at every flux order, so this derivative defect is
not refined in this study. The separately qualified direct-boundary
check in :ref:`gap-boundary-integral-check` does not silently replace
it or convert this combined report into a pass.

Ribbon integration
~~~~~~~~~~~~~~~~~~

The :download:`initial 6/12/24-interval comparison
<../validation/mage_reconstruction_ribbon_convergence_2026-10-04.json>`
keeps flux order 16 and changes only the subdivisions of the magnetic
ribbon integral. Its worst scaled volume Faraday residual falls from
19.078% to 0.27594% to 0.0074905%. The two largest values occur at the
fixed southern closed-line probe, theta 100 degrees, phi 153 degrees,
r=8600 km. At the finest level that probe's residual is 0.0014463%
on the same frozen scales; the worst probe has moved to theta 75
degrees. No probe, time, total solution or equation was removed.

The small final residual alone does **not** pass the uncertainty rule:
the preceding coarse increments are too large. Additional 36/48-interval
reports now qualify the finer result. The original failed three-level
report remains unchanged. The :download:`completed five-level comparison
<../validation/mage_reconstruction_ribbon_fine_convergence_2026-10-04.json>`
keeps the original scales and uses the final two increments, 24 to 36
and 36 to 48, for the declared uncertainty estimate.

.. list-table:: Fine ribbon-integration results
   :header-rows: 1

   * - Angular intervals
     - Worst volume Faraday residual
     - Largest E change from the preceding level
   * - 24
     - 0.00749051%
     - 0.0281984% (from 12)
   * - 36
     - 0.00749048%
     - 0.0000844513%
   * - 48
     - 0.00748999%
     - 0.00000286076%

The maximum estimated Faraday uncertainty is 0.00338246%; the largest
residual-plus-uncertainty at any single measurement is 0.00749079%.
Both satisfy the existing 0.1% residual and 0.01% uncertainty limits
at all 240 probe/time/total combinations. The two maxima occur at
different probes and must not be confused with a single signed
measurement. Individual cap residuals are not monotonic; their changes
are retained in the uncertainty rather than removed from the report.
The E increments show that the reconstructed values themselves stabilize.

All these reconstructions use the same magnetic history; they add no
evolved coordinates, smoothing, input refit or constitutive term. Ampere
and divergence are unchanged when only ribbon integration is varied.
Their zero changes in this sequence therefore do not independently
qualify magnetic-field evaluation. That is the separate flux-order
study above, whose finest settings differ. The passing ribbon control,
the current-field study and the boundary endpoint results are **not**
combined into a full native acceptance. The harmonic boundary-normal
failure remains visible, and ordinary curved loaded Simulation remains
disabled.

Independent work balance on the exact candidate
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :download:`degree-64 history work audit
<../validation/mage_D64_work_incremental_2026-10-04.json>` passes all
60 measurements, retaining reference and response separately and every
rate side. The worst scaled residual is 2.673e-9%, the maximum estimated
quadrature uncertainty is 1.242e-7%, and their maximum sum is 1.253e-7%.
The frozen power scales are 2.87578806e9 and 2.86230891e9 W.

Potential-energy orders are 512/1024/2048, current-energy refinement
factors are 1/1.25/1.5, and independent boundary-power orders are
1024/2048/4096. The upper energy degree is fixed at 8192. Pedersen,
Hall, upper-load and driving work remain separate in the saved report.
This checks the physical work balance of the **saved finite magnetic
reconstruction**, not a new energy metric substituted from the direct
volume evaluator. The current-field harmonic tail is not independently
qualified by this quadrature test.

The more expensive initial 1/2/3 current-quadrature run was stopped
after its first level. Its report remains incomplete and is not part
of the passing result. Reproduce the completed calculation with::

   python -m scripts.tools.check_mage_work \
     simulation/validation-gap-2026-10-03/native-dynamic-convergence-2026-10-04-D64-assembly.npz \
     --potential-orders 512 1024 2048 --current-refinements 1 1.25 1.5 \
     --boundary-orders 1024 2048 4096 --outer-energy-degree 8192 \
     --output docs/validation/mage_D64_work_incremental_2026-10-04.json

The reusable field-line, gap-field, magnetic-energy, impedance,
reconstruction and work tests passed 339 NumPy/JAX cases in this round.
A separate current-boundary, regional-potential and symbolic run passed
222 tests; eight duplicate JAX variants of CPU-only audits were explicitly
skipped. Focused diagnostic tests cover the actual evaluator selection,
manufactured compatible/incompatible Faraday fields, all retained array
axes, and uncertainty that cannot cancel between the two physical sides.
These tests are supporting identities and regressions, not a substitute
for the outstanding native acceptance gates.

.. _gap-combined-reconstruction-budget:

Common-evaluation error budgets (2026-10-07)
--------------------------------------------

This continuation retains the exact degree-64 assembly checkpoint,
input fit, both own-equilibrium initializations, magnetic coordinates
and all 30 rate-side samples from :ref:`gap-common-field-refinement`.
No evolution operator, physical boundary law, smoothing or acceptance
threshold is changed. Evaluation refinements do not silently re-solve
or replace the saved harmonic energy/work assembly.

Closed-endpoint attribution and combined control
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

At the two ionospheric ends of closed ribbon 7, refine the direct
Neumann current field without changing the dynamical current space.
The :download:`combined five-control decision
<../validation/mage_closed7_direct_five_control_acceptance_2026-10-07.json>`
uses the same frozen endpoint/load scales as the preceding
``mage_closed7_direct_flux_acceptance_2026-10-04.json``. Reference,
response and correction remain separate; the correction uses the
larger total scale, not its potentially tiny own amplitude.

Every refinement ends at flux/sheet/image orders 48/224/112, remote
image degree 64, and an eighth-order surface derivative step of
0.001 radians. The direct potential tolerance remains 1e-10.

.. list-table:: Independent endpoint uncertainties, percent of frozen scale
   :header-rows: 1

   * - Refined control
     - Three levels
     - Largest estimated uncertainty
   * - Flux quadrature
     - 16 / 32 / 48
     - 0.00539101%
   * - Sheet quadrature
     - 80 / 128 / 224
     - 0.000000222%
   * - Kelvin image quadrature
     - 40 / 72 / 112
     - 0.00262481%
   * - Surface derivative step
     - 0.004 / 0.002 / 0.001 radians
     - 0.000000416%
   * - Remote-image harmonic cutoff
     - 48 / 56 / 64
     - 0.00176308%

The uncertainties are added **at each measurement**, not by adding
their unrelated maxima. All 180 endpoint/time/state checks pass:
the largest residual is 0.00146190%, combined uncertainty 0.00951470%,
and residual plus uncertainty 0.01036332%. The unchanged limits are
0.1% for residual plus uncertainty and 0.01% for uncertainty alone.
The signed terms, individual increments and source-report hashes are
retained in the decision file. The separate :download:`sheet
<../validation/mage_closed7_direct_sheet_acceptance_2026-10-07.json>`
and :download:`image
<../validation/mage_closed7_direct_image_acceptance_2026-10-07.json>`
decisions remain inspectable too.

For attribution, the same endpoint pair was evaluated with lower
harmonic cutoffs 512/1024/1536/2048 at the fixed 0.001-radian step.
The respective residuals are 3.21312%, 0.68913%, 0.26907% and 0.11161%
on those same scales. This is consistent with a truncated trace
derivative, not a discrepancy removed by changing the dynamical
history. The cutoff sequence is not itself uncertainty-qualified;
the earlier smaller-step harmonic failures remain recorded.

The direct result qualifies **these endpoints and these five controls**.
It does not certify the potential trace, every other endpoint,
the distributional footprint conditions, or the
state-space/energy tail. It does not relabel the harmonic boundary
failure as a pass or establish a uniform smooth reconstruction.

Reproduce each direct normal audit with::

   python -m scripts.tools.check_mage_gap_history \
     simulation/validation-gap-2026-10-03/native-dynamic-convergence-2026-10-04-D64-assembly.npz \
     --endpoint-normals --endpoint-indices 7 \
     --current-field layers --current-boundary layers \
     --flux-order 48 --sheet-order 224 --image-order 112 --image-degree 64 \
     --derivative-step 0.001 --direct-potential-tolerance 1e-10 \
     --output endpoint-report.json

Vary only the named control in each row of the table. Pass the existing
``mage_dynamic_closed64_2026-10-04.json`` as the pilot to
``check_endpoint_acceptance.py`` and supply the five triples with
repeated ``--refinement`` arguments. The combined decision records
the exact input reports. Ribbon integration defaults are irrelevant
to this surface-normal calculation and are explicitly excluded from
its control comparison; no ribbon or other-endpoint mapping pass is
inferred from changing those unused options.

The additional :download:`32/48/64 remote-image cutoff study
<../validation/mage_closed7_direct_five_control_coarse_acceptance_2026-10-07.json>`
does **not** pass when added to those four controls. Its coarse degree-32
residual is 0.74539%, falling to 0.0028497% at degree 48 and 0.0014619%
at degree 64. The combined uncertainty is still 0.75094%, dominated by
the first increment. A small degree-64 residual cannot waive that
uncertainty. This failed coarse comparison is retained separately from
any finer cutoff study; the dynamical state and final degree-64 evaluator
are identical in all of them.

The finer 48/56/64 cutoff path supplies the fifth control in the passing
table above. The degree-56 residual is 0.00142046%, slightly below the
degree-64 value: monotonic residuals are not assumed, and both signed
physical-side increments remain in the estimate. The original
:download:`four-control result
<../validation/mage_closed7_direct_combined_acceptance_2026-10-07.json>`
is retained, but is not substituted for the complete five-control budget.

Common volume evaluation
~~~~~~~~~~~~~~~~~~~~~~~~~~

The :download:`combined volume decision
<../validation/mage_volume_combined_acceptance_2026-10-07.json>` now
combines the two controls that previously ended at different settings.
The final evaluation has flux order 48, sheet order 80, image order 40,
remote-image degree 64, 48 angular ribbon intervals with four Gaussian
nodes each, spatial derivative step 0.001, and direct potential tolerance
1e-10. Both electric boundary laws still use their saved harmonic traces
with analytic singular tails. The volume uses direct current layers.
Neither the evolved coefficients nor the saved energy metric changes.

The two paths end at the **same report**, not merely similar residuals:

* Flux orders 16/32/48 at 48 ribbon intervals.
* Ribbon intervals 24/36/48 at flux order 48.

The pilot remains ``mage_reconstruction_F16_S80_I40_T12_2026-10-04.json``.
It freezes a separate scale at every probe and total, before refinement.
The comparison also retains the response-minus-reference correction,
normalized by the larger total scale. Thus each equation has 360
measurements: four fixed probes, 30 rate-side samples, and three states.

.. list-table:: Common volume budget, percent of frozen physical scale
   :header-rows: 1

   * - Equation
     - Worst residual
     - Combined uncertainty
     - All 360 measurements pass
   * - Faraday
     - 0.00749010%
     - 0.00208761%
     - Yes
   * - Ampere
     - 0.0000356960%
     - 0.000118140%
     - Yes
   * - Divergence-free B
     - 0.00000319204%
     - 0.00126288%
     - Yes
   * - Ideal E
     - 1.39e-14%
     - 2.32e-14%
     - Yes

The largest Faraday residual-plus-uncertainty at a single measurement
is 0.00755908%. Flux and ribbon uncertainties separately reach 0.00173079%
and 0.00075013%; their maxima occur at different measurements. The
comparison sums uncertainties locally before taking the maximum.
The final electric-field changes are 0.000000795% under flux refinement
and 0.000002917% under ribbon refinement. Ampere and divergence do not
depend on the ribbon rule: their zero ribbon increments are construction
facts, not extra independent evidence for the magnetic reconstruction.

Reproduce the four new full-volume reports with::

   python -m scripts.tools.check_mage_gap_history \
     simulation/validation-gap-2026-10-03/native-dynamic-convergence-2026-10-04-D64-assembly.npz \
     --volume --current-field layers --current-boundary harmonic \
     --flux-order 48 --sheet-order 80 --image-order 40 --image-degree 64 \
     --theta-intervals 48 --ribbon-order 4 --derivative-step 0.001 \
     --direct-potential-tolerance 1e-10 --output volume-report.json

The four ``(flux order, theta intervals)`` pairs are ``(32,48)``,
``(48,24)``, ``(48,36)``, and ``(48,48)``. Reuse the completed earlier
``(16,48)`` report. Supply the pilot and the two triples above to
``check_mage_convergence.py`` using repeated ``--volume-refinement``
arguments. Exact source-report paths and hashes are in the decision file.

**Scope:** the volume result qualifies these two controls and these
fixed off-interface probes on the unchanged history. It does not qualify
the remaining volume quadratures, differentiation step, boundary-field
cutoffs, whole-sphere/interface tests, or state-space convergence. The
separate direct closed-endpoint budget uses a different boundary evaluator
and higher sheet/image quadratures; its errors are not silently merged
with this volume decision. Full G2--G6 acceptance remains incomplete,
and the ordinary curved loaded workflow remains disabled.

Retained solve and numerical changes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Inspection of the retained reconstruction/refinement solve confirms
that ``H = L L.T`` and ``z = L.T x`` are invertible Cholesky coordinate
changes. The generator is ``L^-1 W L^-T``; equilibrium uses an ordinary
linear solve and held-input evolution uses the matrix exponential.
No SVD cutoff, eigenvalue clipping or artificial damping is introduced
by this path. Fourier blocks exploit the specified axisymmetric loads,
not a numerical removal of small couplings. This does not remove the
declared finite trial space, native input fit or quadrature errors.

The changes in this round are diagnostic: volume uncertainty can now be
combined only at an identical final evaluation, uses one frozen pilot,
and retains the correction on a total-field scale. Tests reject shared
defects hidden by subtraction, cancellation between physical sides,
rescaled budgets, duplicate controls and different final fields. No
new physical class or production evolution option is added.

The focused reconstruction/budget run passed 60 tests, and a separate
saved-history, boundary-trace, field-line, gap-field and impedance run
passed 303 tests. The selected runs include both NumPy and JAX paths;
explicit CPU diagnostics retain their NumPy-only test configuration.
Ruff formatting/checks and strict Sphinx documentation builds pass.

.. _gap-unified-reconstruction:

2026-10-07: unified reconstruction and native restart
-----------------------------------------------------

The common-field audit was started with the degree-64 native history above and
uses direct current layers for the volume and both electric boundary
laws. It tests every saved sample and both held-input rate sides on all
nine fixed endpoint ribbons. Flux orders 32/48/64 are varied independently
with sheet/image orders 224/112, remote-image degree 64, 48 ribbon
intervals with four Gauss points, and direct potential tolerance 1e-10.
The original pilot reports retain the scales; they are not recomputed
from the finer fields. The source snapshot, fixed-history inputs,
dependency versions, checksums and commands are recorded in the
:download:`reconstruction provenance
<../validation/mage_unified_provenance_2026-10-07.json>`.
The local archives still need a durable external archive before release.
The three field sweeps are still running. The separate
:download:`surface-derivative step check
<../validation/mage_unified_normal_h500_2026-10-07.json>` completed with
step 0.0005: it retains both endpoints of all nine ribbons, both totals
and all 30 held-input rate samples. Its largest peak-in-time normal
Faraday residual divided by the larger peak physical term is 0.06223%.
This is an exploratory summary using that run's own scales, **not** the
frozen-pilot acceptance calculation or a refinement-uncertainty estimate.
The other evaluations must finish before qualifying their differences;
no full-model acceptance follows, and the ordinary curved workflow
remains disabled.

The :download:`native restart audit
<../validation/mage_unified_restart_2026-10-07.json>` reloads the full
experimental magnetic state and prepared forcing, then evolves from
the first midpoint and first interior input knot to the original final
time. Arrays are compared for exact equality after serialization.
At a midpoint the original interval's forcing remains held until its
next native timestamp; at an input knot the new forcing takes effect
without a magnetic-state reset. Both reference and response are tested.

The maximum relative magnetic-energy-norm errors are 1.6243e-13 and
1.6032e-13, respectively. The largest coordinate difference is
5.64e-19 T. Both pass the 0.001 relative restart budget. The norm uses
the original full magnetic metric, not an identity or a clipped spectrum.
Exact Fourier blocks preserve both real phases and Hall coupling;
the diagnostic rejects an operator with nonzero off-block entries.
An independent analytic held-forcing test covers the clock and storage
path without using a saved model trajectory as its expected solution.

Reproduce the restart check with::

   python -m scripts.tools.check_mage_restart \
     simulation/validation-gap-2026-10-03/native-dynamic-convergence-2026-10-04-D64-assembly.npz \
     --output docs/validation/mage_unified_restart_2026-10-07.json

This is a check of the saved experimental state and its time matching,
not acceptance of every field observable, the ordinary Simulation
save/restart path, or the complete model. It changes no physical term,
input, initial equilibrium or state space.

The full fallback-data test suite, with NumPy and JAX selected together,
completed with **4,116 passed, 40 skipped and five warnings** in 3,042.89 s.
The :download:`JUnit record
<../validation/pynamit_full_suite_2026-10-07.xml>` retains individual cases.
Native-provider equivalence was excluded by this run's explicit data
selection; the native gap audit above is a separate computation. The new
restart test passed separately after the full suite had been collected.

The warnings come from CGLS/JAX's requested 1e-15 tolerance. Re-running
the four affected test cases and independently recomputing
``norm(A*(A x - rhs))/norm(A* rhs)`` gave a maximum of 1.565e-14, where
``A*`` denotes the adjoint. The independent solution-comparison tests
passed. Neither the requested tolerance nor the warning was relaxed:
passing those solution checks does not mean that CGLS satisfied 1e-15.

The direct-field sweep remains a separate, expensive validation. One
F48/S224/I112 boundary map took about 35 s while the concurrent audits
were running; the nine endpoint ribbons contain 256 distinct nonzero
quadrature nodes. This is not an isolated performance benchmark, but it
rules out treating the full sweep as a short test. Subsequent audit
invocations now save the independent normal-Faraday terms before ribbon
reconstruction, retaining ``completed=False`` until all requested checks
finish. This checkpoint-writing change does not alter field values or
the already-running source snapshot.
All seven focused restart and saved-field callback cases pass after that
change; Ruff and the strict Sphinx build also pass.

A later bounded-cache change reuses exact zero-longitude current maps
within one prepared evaluator; it changes no quadrature or field formula.
The field-line induction, gap reconstruction, current-potential, native
history and impedance-ribbon test files then passed together on NumPy/JAX:
**297 passed, 8 skipped** in 1,097.69 s. The skips avoid repeating CPU-only
refinement audits under JAX. Independent analytic ribbon flux, cache
eviction and exact-coordinate separation remain tested.
For one 1,000-coordinate F48/S224/I112 NumPy probe, setup took 32.80 s;
20 repeated queries with 60 batched field applications per query averaged
0.108 ms. A fresh uncached assembly took 34.42 s and was bitwise identical.
Concurrent audits were running; this is a scoped reuse measurement, not
a full-simulation speedup. The native sweeps above had already loaded
their frozen sources and do not use this later cache change.

.. _gap-independent-subspaces:

Independent native state-space re-solves (2026-10-07)
-------------------------------------------------------

The :download:`completed independent subspace study
<../validation/mage_subspace_convergence_2026-10-07.json>` changes current,
cap and upper-potential spaces separately, retaining the degree-64 closed
potential, unchanged MAGE input and both loads' own initial equilibria.
It includes every one of the 21 saved states and all 30 rate-side samples.
The accompanying NPZ stores each re-solved state and rate in the parent's
physical coordinate ordering; removed coordinates are exactly zero.

For a coordinate injection P the reduced equations are

.. math::

   H_s=P^T H P,\qquad W_s=P^T H A P,\qquad F_s=P^T H f,
   \qquad H_s\dot x_s=W_s x_s+F_s.

Deleting rows and columns from A would not give these equations when H
is nondiagonal. Cholesky supplies an invertible energy-coordinate change;
there is no truncation of eigenvalues, regularization or retuning of the
input. Both real longitude phases and their Hall coupling stay together.
The saved generators have exactly invariant absolute-Fourier-order blocks.
The saved metric has off-block quadrature roundoff of 4.159e-16 relative
Frobenius norm after diagonal normalization. The solves use its analytic
Fourier symmetry; error norms and the subsequent projected-equation check
use the original **full** H. The largest latter residual is 9.752e-12
relative to the physical sides, so that separation is checked rather than
silently assumed harmless.

The table gives the largest change over both totals, their correction,
all times and **both** successive refinement increments. Values are
percent of the frozen parent peak magnetic-energy norm, with a separate
scale for rates; the correction uses the larger total scale.

.. list-table:: Independent state refinements
   :header-rows: 1

   * - Coordinate family
     - Degrees
     - State increment
     - Rate increment
   * - Current
     - 16 / 20 / 24
     - 0.0031455%
     - 0.0184267%
   * - Cap potential
     - 32 / 48 / 64
     - 6.092e-9%
     - 5.410e-8%
   * - Ordinary upper harmonics
     - 96 / 144 / 192
     - 0.00005998%
     - 0.0022463%

These all lie below 0.25% in the reported norms. Current refinement
retains the net-current constraint and both sheet families. Upper
refinement retains the parent's two singular profiles per longitude
phase **unchanged**: it removes ordinary harmonic coordinates, not the
profiles' high-degree content. These are precisely nested spaces, not
independently reorthogonalized singular bases at each cutoff.

The separate :download:`physical-energy calculation
<../validation/mage_subspace_energy_2026-10-07.json>` evaluates
:math:`U=x^T H x/2` from these saved re-solves. The reported correction is
:math:`U_{\rm response}-U_{\rm reference}`, not the energy of their field
difference; the cross term is retained. The largest energy increment
over every family, state and time is 4.428e-8% of the frozen total-energy
scale. That single observable passes the two-increment budget. The
smallness of a global energy change is **not** a bound on pointwise E,
spatial derivatives, the declared finite-area field measurements or
unrepresented state-space tails. The combined-finer-space test remains
separate; G2 is still partial.

Reproduce all re-solves and their energy summaries with::

   python -m scripts.tools.check_mage_subspaces \
     simulation/validation-gap-2026-10-03/native-dynamic-convergence-2026-10-04-D64-assembly.npz \
     --current-degrees 16 20 24 --cap-degrees 32 48 64 \
     --upper-degrees 96 144 192 \
     --output docs/validation/mage_subspace_convergence_2026-10-07.json

The first run completed in 630.86 s while the field audits ran concurrently.
The energy postprocessing was then applied to its unchanged saved arrays;
the current driver also writes those energies directly. Four focused tests
cover a nondiagonal manufactured metric against an independent matrix
exponential, equality of the retained current subspaces, the energy cross
term, and the complete saved-history driver including both sides of an
input knot. All four pass; no production simulation equations changed.
Together with the endpoint and convergence comparison tests, 24 focused
cases pass. An additional NumPy/JAX run of the symbolic-physics, radial
induction, nonaxisymmetric impedance and reference/correction tests passes
all 153 cases in 140.62 s. SymPy 1.14.0 is a test-only dependency, not a
production solver. Ruff formatting/checks and strict Sphinx also pass.
The :download:`source and result manifest
<../validation/mage_subspace_provenance_2026-10-07.json>` records the command,
dependency versions, local source archive and hashes of the checkpoint,
re-solved arrays and numerical reports. It does not substitute for the
external durable archive still required by G6.

.. _gap-native-observables:

Finite-area native field measurements (2026-10-07)
--------------------------------------------------

``check_mage_observables.py`` reads the saved current/cap/upper re-solves
and the closed-degree 32/48/64 histories. It evaluates physical K_theta,
K_phi, E_theta, E_phi and Br through one fixed field map at all 21 output
times. No new evolution or input fit is performed. It uses the contract's
2/5-degree C2 latitude tests, both footprints and the fixed even-degree
centres that fit on the sphere, retaining cosine/sine phases through m=12.
The three measurement quadratures are 16/24/32 nodes per split panel.

The initial 2-degree/order-16 rule gives the following largest refinement
increments across both totals, their correction and all saved times.
The first column uses each band's frozen peak longitudinal RMS; the
second uses the frozen peak of each retained phase separately.

.. list-table:: Preliminary finite-area increments
   :header-rows: 1

   * - State family
     - Total-field-scale increment
     - Per-phase increment
   * - Current 16/20/24
     - 0.0525821%
     - 0.989845%
   * - Cap 32/48/64
     - 0.00001177%
     - 0.0163234%
   * - Upper 96/144/192
     - 0.000009575%
     - 0.00182291%
   * - Closed 32/48/64
     - 0.000804025%
     - 0.102056%

The observer has now completed all three quadrature rules (2611 seconds).
The current per-phase change **fails** the 0.25% increment target.
It must not be hidden by the smaller aggregate change. The 2-degree
rule has 0.018904% maximum quadrature uncertainty, exceeding the 0.01%
allowance. This occurs in Br near the southern footprint, sine m=2,
at the initial reference state of the degree-16 current history.
The 5-degree rule has 9.9274e-7% maximum uncertainty and passes that
control. Current-field degree 2048 and normal continuation degree
1024 remain independently unqualified. These results do not pass G2.
Phases above the exact native
m<=6 field band use a declared absolute total-field budget rather than
roundoff as their denominator. All dimensional scales and signed moments
are saved in the completed report's accompanying NPZ.

The same evaluator reports the analytic E_phi jump at both footprints,
including the paired and terminating sheets. This is not the entire
volume-separatrix test. Cached current-coefficient projection is prepared
once and reused across spatial batches; it does not change the measured
fields. Independent Fourier normalization and streaming tests pass.
The boundary-map forward/adjoint/materialized checks, together with the
observable helpers, pass 58 NumPy/JAX tests.

Reproduce the observer with::

   python -m scripts.tools.check_mage_observables \
     docs/validation/mage_subspace_convergence_2026-10-07.json \
     --closed-checkpoints \
       simulation/validation-gap-2026-10-03/native-dynamic-convergence-2026-10-04-D32-assembly.npz \
       simulation/validation-gap-2026-10-03/native-dynamic-convergence-2026-10-04-D48-assembly.npz \
     --orders 16 24 32 \
     --output docs/validation/mage_observables_prepared_2026-10-07.json

.. _gap-native-load-extensions:

Coupled native load extensions (2026-10-07)
-------------------------------------------

``check_mage_loads.py`` implements the two missing G5 comparisons on
the unchanged native candidate: the longitude-dependent conductance
and the same load with the declared synthetic azimuthal sheet drive.
It retains H, the upper impedance, incoming samples, input timestamps,
all current sheets and both potential traces. It changes only the
physical lower-boundary work and, for the second case, adds the explicit
sheet forcing. There is no additional magnetospheric state.

For conductance factor f=A+B*cos(phi), with A>|B|, its reciprocal has
the analytic cosine moments

.. math::

   C_k={q^{|k|}\over\sqrt{A^2-B^2}},\qquad
   q={-B\over A+\sqrt{A^2-B^2}},

   \langle\cos(m\varphi)\cos(n\varphi)/f\rangle
      ={C_{m-n}+C_{m+n}\over2},\qquad
   \langle\sin(m\varphi)\sin(n\varphi)/f\rangle
      ={C_{m-n}-C_{m+n}\over2}.

Mixed sine/cosine moments vanish by parity. This integrates the full
reciprocal conductance, not a truncated Fourier approximation to it.
Real vector components retain their quarter-phase partners, and Hall
work remains nonsymmetric. Every cross-order block is assembled: the
axisymmetric independent-``|m|`` solve is **not** valid for these loads.
The model state is still finite in longitude and must be refined.

The physical update is simply

.. math::

   W_{\rm new}=H A_{\rm old}
      -\int K_{\rm test}\cdot(R_{\rm new}-R_{\rm old})K\,dS,
   \qquad F_f=-\int K_{\rm test}\cdot E_f\,dS.

Both replays use an invertible Cholesky energy-coordinate change and
ordinary held-input exponential evolution. The sheet-drive amplitudes
are saved explicitly, including their input clock. Rate samples use
the appropriate forcing on each side of every knot; they are not
finite differences of saved states. The added drive vanishes initially,
so the two new cases share their own initial equilibrium.

Four focused tests compare reciprocal moments with direct longitude
quadrature, full vector traces and work for both dipole polarities,
and a complete small replay with an independent augmented-matrix
exponential. The latter includes the sheet-drive rate jump and stored
arrays. All four pass. These are assembly and replay tests, not spatial
Faraday validation of the new native histories. Together with subspace
and observable tests, ten focused tests pass.

The native full-space run uses the original lower-work order 3200::

   python -m scripts.tools.check_mage_loads \
     simulation/validation-gap-2026-10-03/native-dynamic-convergence-2026-10-04-D64-assembly.npz \
     --work-order 3200 \
     --output docs/validation/mage_longitude_loads_Q3200_2026-10-07.json

Both native replays completed in 5988 seconds. Their worst full projected
equation residuals are 3.077e-10 and 2.047e-10 relative, respectively.
Both start at 5.529381e11 J; their minimum energies over the saved times
are 5.084697e11 and 5.015898e11 J. These driven histories need not have
monotonically decreasing energy. The work including E_f must be audited
independently before drawing a physical energy-balance conclusion.

Completion of these replays alone does not pass G5. Latitude and state
longitude refinements, field observables, interface equations, and the
independent work audit including E_f remain required. The pilot-only
field observer intentionally rejects a longitude-dependent load rather
than applying a false bandlimit to its electric field.

.. _gap-axisymmetric-current-refinement:

Resolving the largest current-space warning (2026-10-07)
------------------------------------------------------------------------

The completed full observer localizes its largest current increment to
K_theta at colatitude 154 degrees, m=0, in the initial reference state.
Current degree 16 to 20 changes it by 1.047047e-6 A/m against the frozen
1.057788e-4 A/m scale (0.989845%). The degree-20 to degree-24 maximum
is elsewhere: m=6 K_theta at the equator in the final reference state,
1.000420e-10 A/m against 2.755090e-8 A/m (0.363117%).

For m=0 the current-generated field is exactly toroidal: all poloidal
Green coefficients vanish, including those of both current-sheet families.
The existing complete assembly/evolution driver can therefore re-solve
that invariant sector without a large poloidal expansion. No input is
refitted, the current and potential coordinates still evolve together,
and each load starts at its own equilibrium. The fixed native m=0 inputs,
geometry, conductances and model assumptions are checked against the
hashed full pilot. Only the current state degree changes between the
three new histories. This separation is valid for the axisymmetric loads,
not for the new longitude-dependent load.

The degree-24 baseline reproduces the full pilot's m=0 measurements to
5.424e-8 of the frozen scale. It independently uses upper-boundary order
3200 instead of 512; the agreement is measured, not inferred from labels.
Closed/cap degrees remain 64, the upper degree 192, and the normal
continuation 1024. The new 24/28/32 re-solves give:

.. list-table:: Maximum increments over all five fields, bands, times and totals
   :header-rows: 1

   * - Latitude half-width
     - Current 24 to 28
     - Current 28 to 32
   * - 2 degrees
     - 0.00171316%
     - 0.00138503%
   * - 5 degrees
     - 0.00104792%
     - 0.000755706%

All four numbers pass the fixed 0.25% increment limit. Independent
measurement orders 32/48/64 change these moments by at most 8.577e-9
of the frozen scale (2 degrees), or 1.064e-13 (5 degrees).
The :download:`degree-refinement report
<../validation/mage_axisymmetric_current_2026-10-07.json>` and
:download:`finer measurement report
<../validation/mage_axisymmetric_current_Q64_2026-10-07.json>` retain
the dimensional scales, worst locations and hashed sources; their NPZ
companions retain the measurements. Exact-toroidal tests compare the
degree-1 and degree-24 field evaluators, including both current sheets,
under NumPy and JAX.

This resolves the largest warning, not all of G2. The nonaxisymmetric
m=6 current refinement, other field cutoffs, and a combined finer-space
re-solve are still required. Axisymmetric convergence cannot certify
the nonaxisymmetric current reconstruction.

.. _gap-completed-endpoint-flux:

Completed common-field endpoint flux refinement (2026-10-07)
------------------------------------------------------------------------

All endpoint arrays from the common F=32/48/64, S=224, I=112,
L=64, T=48, Q=4, h=0.001 audits have finished. The F=32 volume
audit has also finished; the higher-order volume audits were still
running at this assessment. ``check_endpoint_acceptance --endpoints-only``
can assess the complete, finite endpoint arrays without falsely marking
their parent volume reports complete. It rejects missing or truncated
physical terms, preserves the frozen pilots and all rate sides, and
records endpoint hashes separately from the changing parent reports.
It does not relax any numerical acceptance condition.

.. list-table:: Same field representation, nine field-line pairs and 30 rate samples
   :header-rows: 1

   * - Endpoint equation
     - Maximum residual
     - Maximum flux-quadrature uncertainty
     - Maximum residual plus uncertainty
     - Pass for this control
   * - Mapped E versus endpoint law
     - 0.000839656%
     - 0.00147232%
     - 0.00231195%
     - Yes
   * - Normal Faraday
     - 0.0195808%
     - 0.260573%
     - 0.280154%
     - No

The mapped-E comparison includes both total solutions and their difference,
not just the correction. Its :download:`acceptance report
<../validation/mage_endpoint_electric_flux_budget_2026-10-07.json>` qualifies
only flux quadrature, not the untested controls or full reconstruction.
The :download:`normal-Faraday report
<../validation/mage_endpoint_normal_flux_budget_2026-10-07.json>` is a
failure of this diagnostic uncertainty budget, despite a residual below
0.1%. In particular, the large coarse-to-middle increment cannot be
discarded to call the final level converged.

The F=32 volume Faraday maximum is 0.00939036% on the original frozen
physical scale. Ratios to each instant's almost-zero equilibrium rate
can be enormous; those ratios are not the acceptance criterion.
This completed coarse measurement alone has no independently qualified
uncertainty and is not a pass for the common volume reconstruction.

Br measurement quadrature, with unchanged physical fields (2026-10-07)
------------------------------------------------------------------------

The Br-only observer refines measurement orders to 32/48/64 using the
original nine histories, all phases, times, fields' normal continuation
and frozen scales. The new order-32 measurements and both sets of frozen
scales match the earlier full observer **exactly**. The normal operator
does not depend on the current-field cutoff: its current contribution
has zero normal trace by construction. No state is re-solved here.

The :download:`completed Br diagnostic report
<../validation/mage_normal_observables_2026-10-07.json>` reports maximum
uncertainties of 9.330e-7% (2 degrees) and 1.075e-10% (5 degrees).
Both pass the 0.01% diagnostic allowance, resolving the earlier Br
quadrature warning without changing a denominator or equation.
The calculation took 546 seconds. Reproduce it with::

   python -m scripts.tools.check_mage_observables \
     docs/validation/mage_subspace_convergence_2026-10-07.json \
     --closed-checkpoints \
       simulation/validation-gap-2026-10-03/native-dynamic-convergence-2026-10-04-D32-assembly.npz \
       simulation/validation-gap-2026-10-03/native-dynamic-convergence-2026-10-04-D48-assembly.npz \
     --normal-only docs/validation/mage_observables_prepared_2026-10-07.json \
     --orders 32 48 64 \
     --output docs/validation/mage_normal_observables_2026-10-07.json

This does not qualify the normal-field continuation cutoff. It also
does not qualify a different field's quadrature: the old 2-degree
E_theta measurement still has a 0.0130614% uncertainty at the equator,
sine m=6, in the upper-degree-144 reference history. The other K/E
components pass their original measurement-quadrature allowances.
That remaining E_theta measurement must be refined rather than being
silently covered by the Br-only result.

.. _gap-electric-observer-refinement:

Electric-field measurement quadrature resolved (2026-10-07)
------------------------------------------------------------------

The remaining 2-degree E_theta quadrature warning is resolved by
orders 32/48/64 at the same equatorial and footprint bands. All five
fields, nine histories, real longitude phases and 21 output times are
retained. Scales are selected from the original observer's saved arrays,
not recomputed from these measurements. The selected bands are existing
physical tests; this does not move probes away from the difficult region.

The :download:`completed selected-band report
<../validation/mage_equator_observables_Q64_2026-10-07.json>` has maximum
uncertainty 1.385375e-6%, below the 0.01% diagnostic allowance. The earlier
0.0130614% E_theta warning was measurement error, not a demonstrated
change to the evolved solution. Reproduce the refinement with::

   python -m scripts.tools.check_mage_observables \
     docs/validation/mage_subspace_convergence_2026-10-07.json \
     --closed-checkpoints \
       simulation/validation-gap-2026-10-03/native-dynamic-convergence-2026-10-04-D32-assembly.npz \
       simulation/validation-gap-2026-10-03/native-dynamic-convergence-2026-10-04-D48-assembly.npz \
     --frozen-scales docs/validation/mage_observables_prepared_2026-10-07.json \
     --centres 90 --half-widths 2 --orders 32 48 64 \
     --output docs/validation/mage_equator_observables_Q64_2026-10-07.json

The independently computed current-degree 20-to-24 m=6 field increment
remains 0.363117%. Accurate measurement does not resolve that state-space
warning. Current-field cutoffs, the combined finer solve and the other
model acceptance gates remain separate requirements.

.. _gap-targeted-endpoint-flux:

Worst endpoint flux uncertainty resolved (2026-10-07)
-----------------------------------------------------------------------

The pair-0 normal-Faraday audit now uses flux orders 96/128/160 with
the same sheet order 224, image order 112, image degree 64 and spatial
derivative step 0.001. Both endpoints, all 30 rate samples, both totals
and their correction are retained. The :download:`acceptance report
<../validation/mage_endpoint0_normal_flux_budget_2026-10-07.json>` uses
the original frozen physical scales and the larger last two increments
of each physical side separately.

The maximum residual is 0.000644992%, diagnostic uncertainty 0.00223856%,
and their combined maximum 0.00277884%. These pass the unchanged 0.1%
equation and 0.01% diagnostic budgets for this pair and this control.
The earlier coarse quadrature failure is not deleted or reclassified.
Four other pairs still need their finer uncertainty checks; source,
image and derivative controls remain separate from flux convergence.

Reproduce the acceptance comparison with::

   python -m scripts.tools.check_endpoint_acceptance \
     docs/validation/mage_dynamic_closed64_2026-10-04.json \
     --equation normal_faraday --refinement \
       docs/validation/mage_target_ribbon0_F96_S224_I112_h1000_2026-10-07.json \
       docs/validation/mage_target_ribbon0_F128_S224_I112_h1000_2026-10-07.json \
       docs/validation/mage_target_ribbon0_F160_S224_I112_h1000_2026-10-07.json \
     --output docs/validation/mage_endpoint0_normal_flux_budget_2026-10-07.json

Isolating current-space refinement from boundary quadrature (2026-10-07)
--------------------------------------------------------------------------------

The first nonaxisymmetric m=6 current-degree 24/28/32 experiment did
not reproduce its parent baseline: its largest 2-degree field difference
was 1.700423%, and its last two refinement increments were 1.201902%
and 1.251793%. These numbers are **not** qualified current-space
convergence evidence. Its boundary Green integrals used order 64,
whereas both parent boundary tables used order 192. The refinement
therefore mixed state and field-integration changes. The upper table
was also truncated from the lower table instead of independently
retaining the parent's upper field cutoff and quadrature.

The diagnostic now requires separate lower and upper tables and checks
their Green order, source order, harmonic degree and integration method
against the parent before assembly. A regression test rejects changes
to either boundary's controls. The potential spaces, incoming data,
load laws, clock, observable scales and acceptance thresholds are
unchanged. Matching these settings is necessary, not itself proof of
convergence of their quadrature.
The baseline re-solve must reproduce every retained finite-area observable
within the existing 0.01% diagnostic allowance before the new current
increments can qualify. Small refinement increments alone cannot hide
a changed baseline.

As a separate numerical check, assembling work from energy-normalized
field maps before integration and restricting nested spaces by a full
QR factorization changes the earlier histories by about 1.2e-12 in
relative magnetic-energy norm. It does **not** cure the mismatch above.
The QR retains every coordinate and introduces no cutoff or damping.
The two failed experiments are preserved in :download:`coefficient-space
assembly <../validation/mage_current_sector6_2026-10-07.json>` and
:download:`energy-space assembly
<../validation/mage_current_sector6_energy_2026-10-07.json>`.

.. _gap-matched-current-sector:

Matched nonaxisymmetric current refinement passes (2026-10-07)
------------------------------------------------------------------------

The :download:`matched m=6 report
<../validation/mage_current_sector6_matched_2026-10-07.json>` repeats
degrees 24/28/32 with Green order 192 at both spheres, lower field
degree 2048 and upper degree 1024, matching the original tables.
Both real phases, all five fields, both totals and their correction,
every original 2-degree/5-degree latitude window and all 21 output
times are measured. The volume-field degree and quadrature, magnetic
energy quadrature, potential spaces and physical input remain unchanged.

The baseline energy-norm difference falls from 4.129e-6 to 7.495e-10.
Retained Green coefficients agree with their original tables to
2.143e-12 (lower) and 5.357e-13 (upper) in relative Frobenius norm.
This isolates the earlier boundary-quadrature confounder; merely
changing linear-algebra coordinates did not fix it.

.. list-table:: Maximum differences on the original frozen scales
   :header-rows: 1

   * - Window
     - Baseline re-solve
     - Current 24 to 28
     - Current 28 to 32
     - Measurement uncertainty
   * - 2 degrees
     - 0.0000190592%
     - 0.167590%
     - 0.232549%
     - 0.000000896212%
   * - 5 degrees
     - 0.0000109080%
     - 0.0620866%
     - 0.121189%
     - 0.000000120432%

The baseline and uncertainty pass the 0.01% diagnostic allowance;
both increments pass the 0.25% limit. The increments are **not
monotone**. This is a pass of the declared finite-scale two-increment
test, not an asymptotic error theorem or evidence that every further
refinement must improve monotonically. It does not qualify the
current-field cutoffs, independent integration controls, combined
finer space, other loads, or full reconstruction gates.

The run took 695 seconds after Green-table preparation. Reproduce it
with the separately saved matched tables::

   python -m scripts.tools.check_mage_current_sector \
     simulation/validation-gap-2026-10-03/native-dynamic-convergence-2026-10-04-D64-assembly.npz \
     simulation/validation-gap-2026-10-07/current32-sector6-field256-P64.npz \
     simulation/validation-gap-2026-10-07/current32-sector6-boundary2048-G192.npz \
     simulation/validation-gap-2026-10-07/current32-sector6-boundary1024-G192.npz \
     --degrees 24 28 32 \
     --pilot docs/validation/mage_observables_prepared_2026-10-07.json \
     --output docs/validation/mage_current_sector6_matched_2026-10-07.json

.. _gap-current-interface-evidence:

Current-trajectory interface evidence (2026-10-07)
--------------------------------------------------

The :download:`exact checkpoint comparison
<../validation/mage_checkpoint_identity_2026-10-07.json>` establishes
that the energy-refined footprint-tested history and the current D64
baseline contain **identical numerical data**. All 15 arrays have the
same dtype, shape and bytes: both generators, energy metrics, potential
maps, forcing, input coefficients, times, states and rates. The sole
metadata difference is the later assembly's provenance. The comparison
records both checkpoint hashes and each array's hash.

Consequently the 4,680 passing footprint weak-Faraday measurements in
:ref:`gap-corrected-history-acceptance` apply to the current trajectory,
with the same field evaluator and unchanged pilot scales. Their maximum
scaled residuals are 0.000267505% and 0.0000291205% at 2 and 5 degrees;
the corresponding maximum diagnostic uncertainties are 0.000644916%
and 0.0000103828%. This avoids repeating an identical calculation. It
does not transfer the result to a different boundary representation,
finer state space, initial state or load.

The analytic one-sided electric jump is a separate requirement. The
:download:`matched m=6 jump audit
<../validation/mage_sector6_interface_review_2026-10-07.json>` applies
the unchanged jump formula to the saved degree-24/28/32 sector re-solves.
For an axisymmetric load and this single Fourier sector, values at
longitude 0 and pi/(2m) are the exact cosine/sine coefficients. Their
Euclidean norm gives the longitude supremum. No field-line quadrature,
derivative step, fitted field, new state or smoothing enters this check.

.. list-table:: Largest absolute footprint E_phi jump in the m=6 sector
   :header-rows: 1

   * - Current degree
     - Reference (nV/m)
     - Response (nV/m)
     - Correction (nV/m)
   * - 24
     - 0.348755
     - 0.391228
     - 0.105138
   * - 28
     - 1.157648
     - 1.224476
     - 0.286735
   * - 32
     - 3.131154
     - 3.849989
     - 0.855566

Maxima retain both hemispheres and every saved time. The report saves
the signed coefficients, source hashes and executable reproduction
command. The small dimensional values do **not** establish pointwise
interface convergence: they grow under this current-only refinement.
This does not contradict the passing finite-area increments, which
measure different quantities, and is not by itself evidence of a
missing physical equation. It leaves the already-required joint
current/potential refinement and distributional checks unresolved.
No interface constraint has been imposed and no acceptance threshold
has been changed.

.. _gap-joint-sector-refinement:

Joint refinement separates resolved fields from the trace warning (2026-10-07)
--------------------------------------------------------------------------------

The :download:`joint m=6 re-solve
<../validation/mage_joint_sector6_2026-10-07.json>` varies current and
closed-region magnetic-potential degrees together: 24/64, 28/96, 32/128.
Both real Fourier phases and their Hall coupling remain present. Caps
stay at degree 64, upper potential at 192, and all field cutoffs,
integration controls, native inputs, times and loads are retained.
Each total starts from its own equilibrium. This is a state-space
experiment, not a change of physics, interface condition or smoothing.

The lower-potential Newton energy is reassembled at the parent's
quadrature order 2048, including its image and upper-potential cross
terms. Only the requested exact Fourier block is integrated; empty
blocks need no kernel calculation. A small physical regression compares
this block against an independently assembled full-space energy.
The native baseline agrees with its parent to 7.495003e-10 in relative
magnetic-energy norm. The complete run took 714 seconds after table
preparation; 83 focused tests passed.

.. list-table:: Joint finite-area differences on unchanged frozen scales
   :header-rows: 1

   * - Window
     - 24/64 to 28/96
     - 28/96 to 32/128
     - 32/128 versus original baseline
     - Measurement uncertainty
   * - 2 degrees
     - 0.174222%
     - 0.244988%
     - 0.136560%
     - 0.000000896212%
   * - 5 degrees
     - 0.0681972%
     - 0.126985%
     - 0.109182%
     - 0.000000139094%

All five fields, both totals and their correction, both real phases,
every original window and all 21 output times are retained. The two
increments pass 0.25%; the baseline-to-fine differences pass 0.5%.
The latter compare directly against the original frozen pilot, not
against the nearest refinement. Successive signed changes can cancel,
so the smaller baseline-to-fine value is not a contradiction. This
does not qualify the full all-sector/all-family combined-finer gate.

The analytic interface diagnostic gives a different answer:

.. list-table:: Largest response E_phi jump, nV/m
   :header-rows: 1

   * - Current / closed-potential degree
     - Own equilibrium
     - All output times
   * - 24 / 64
     - 0.222879
     - 0.391226
   * - 28 / 96
     - 0.207762
     - 0.529620
   * - 32 / 128
     - 0.143722
     - 2.263895

The transient trace does **not** converge monotonically along this path.
Its small dimensional size does not change that conclusion. To isolate
potential resolution, the :download:`fixed-current experiment
<../validation/mage_fixed_current32_trace_2026-10-07.json>` retains all
degree-32 current coordinates and restricts the same physical H, W and F
to closed degrees 64/96/128. The corresponding maximum response jumps
are **3.849993, 0.995601 and 2.263895 nV/m**. The degree-64 re-solve
reproduces the earlier current-only trajectory to 9.570020e-13 in
relative energy norm; the degree-128 trajectory is the same saved joint
solution. No new quadrature enters this isolation.

Thus additional potential modes can reduce the jump, but they are not
alone a demonstrated cure. The contrast between the steady and dynamic
checks motivates isolating the magnetic-energy and boundary-field
approximations at fixed state space. It does not identify either as
the cause, establish an asymptotic nonzero jump, or prove missing physics.
Do not add an interface constraint or damping to manufacture a pass.

The :download:`review and artifact hashes
<../validation/mage_joint_refinement_review_2026-10-07.json>` retain the
original-scale comparison, initial traces and exact source archives.
The joint report also saves signed trace coefficients in its moments
checkpoint. Reproduce the native joint solve with::

   python -m scripts.tools.check_mage_current_sector \
     simulation/validation-gap-2026-10-03/native-dynamic-convergence-2026-10-04-D64-assembly.npz \
     simulation/validation-gap-2026-10-07/current32-sector6-field256-P64.npz \
     simulation/validation-gap-2026-10-07/current32-sector6-boundary2048-G192.npz \
     simulation/validation-gap-2026-10-07/current32-sector6-boundary1024-G192.npz \
     --degrees 24 28 32 --closed-degrees 64 96 128 \
     --pilot docs/validation/mage_observables_prepared_2026-10-07.json \
     --output docs/validation/mage_joint_sector6_2026-10-07.json

For the one-off fixed-current isolation, extract the source in
``simulation/validation-gap-2026-10-07/fixed-current-trace-driver.tar.gz``
to an empty directory and run it from the repository root with the same
environment. The archive removes reliance on the original temporary path.

.. _gap-remaining-endpoint-flux:

One endpoint flux-uncertainty failure remains (2026-10-07)
-----------------------------------------------------------------------

The :download:`remaining endpoint budget
<../validation/mage_remaining_endpoint_normal_flux_budget_2026-10-07.json>`
compares direct-current flux quadratures 96/128/160 at field-line pairs
1, 3, 4 and 5. Geometry, history, both rate limits and physical scales
remain fixed. Each pair retains both endpoints, 30 rate samples and
reference/response/correction, giving 180 measurements per pair.

.. list-table:: Maximum normal-Faraday percentages on frozen scales
   :header-rows: 1

   * - Pair
     - Residual
     - Uncertainty
     - Residual plus uncertainty
     - Measurements passing
   * - 1
     - 0.000412284%
     - 0.000177330%
     - 0.000437145%
     - 180 / 180
   * - 3
     - 0.000361932%
     - 0.002091004%
     - 0.002272630%
     - 180 / 180
   * - 4
     - 0.001408105%
     - 0.000556174%
     - 0.001903575%
     - 180 / 180
   * - 5
     - 0.024260137%
     - 0.030168823%
     - 0.054386040%
     - 150 / 180

All combined bounds are below 0.1%, but pair 5 exceeds the independent
0.01% uncertainty allowance. Its lower/upper colatitudes are
129.355484/110.267901 degrees at longitude 303 degrees. It remains
unqualified: a small combined bound cannot waive the separate requirement
that the diagnostic resolve that bound. Three of the four outstanding
flux paths are now qualified; other independent controls and the complete
G3 reconstruction gate are not established by this result.

Reproduce the budget with::

   python -m scripts.tools.check_endpoint_acceptance \
     docs/validation/mage_dynamic_closed64_2026-10-04.json \
     --equation normal_faraday --refinement \
       docs/validation/mage_remaining_endpoints_F96_S224_I112_h1000_2026-10-07.json \
       docs/validation/mage_remaining_endpoints_F128_S224_I112_h1000_2026-10-07.json \
       docs/validation/mage_remaining_endpoints_F160_S224_I112_h1000_2026-10-07.json \
     --output docs/validation/mage_remaining_endpoint_normal_flux_budget_2026-10-07.json

.. _gap-footprint-causal-audit:

Isolating the footprint trace discrepancy (2026-10-07)
------------------------------------------------------

These experiments distinguish a cause from a change that merely makes a
small residual smaller. Keep the native input, output clock, both load
laws and their separate initial equilibria. For assembly experiments,
fix the m=6 state at current degree 32, closed-potential degree 128,
cap degree 64 and upper-potential degree 192. Its maximum response
footprint jump is 2.263895474 nV/m. Each changed form is followed by
a complete re-solve, not a post-processing adjustment of the jump.

For H=L L^T and the saved factor L0, C=L^-1 L0 gives
W_new=C W_old C^T and F_new=C F_old in energy coordinates.
This preserves the physical work and incoming drive when only magnetic
storage changes. Upper-boundary refinement instead reassembles both
its work and the incoming-work projection using the same physical input.
Changing only the load matrix there would change the boundary problem.

.. list-table:: Fixed-state causal tests: maximum response jump
   :header-rows: 1

   * - Numerical control
     - Refined value (nV/m)
     - Finding
   * - Potential-energy quadrature 2048 to 4096
     - 2.263894602
     - Not the dominant cause
   * - Lower boundary-work quadrature 3200 to 6400
     - 2.263897842
     - Not the dominant cause
   * - Current-energy angular quadrature 192 to 384
     - 2.263891274
     - Not the dominant cause
   * - Upper boundary-work quadrature 512 to 2048
     - 2.263895020
     - Not the dominant cause
   * - Current-energy radial panels 32 to 64
     - 2.205488696
     - A 2.6% effect on the jump, not a cure

The reports retain both total trajectories and the correction:
:download:`potential energy
<../validation/mage_sector_potential_energy_2026-10-07.json>`,
:download:`lower boundary work
<../validation/mage_sector_inner_work_2026-10-07.json>`,
:download:`current angular energy
<../validation/mage_sector_current_energy_2026-10-07.json>`,
:download:`upper boundary work
<../validation/mage_sector_upper_work_2026-10-07.json>` and
:download:`current radial energy
<../validation/mage_sector_current_energy_P64_2026-10-07.json>`.
The radial change aligns integration panels with the stored field's
Hermite intervals. It does not refine that stored field itself.

The :download:`balanced state-space experiment
<../validation/mage_balanced_sector6_2026-10-07.json>` refines currents
24/28/32 and both closed and cap potentials 64/96/128. Both 2-degree
finite-area increments pass the unchanged 0.25% limit: 0.174160% and
0.244895%. The maximum response jump is 0.391227, 1.518027 and
1.784974 nV/m. More cap modes are therefore not a demonstrated cure.
The driver now accepts ``--cap-degrees`` alongside ``--closed-degrees``;
tests check current-only, closed-only, cap-only and balanced refinement
against independently assembled full-space forms.

Interpret the jump using its physical terms, not its cancelled magnitude:

.. math::

   [E_\phi]
   ={\eta_H h_r[B_\phi]-\eta_P[(\nabla_\Omega u)_\theta]\over\mu_0}.

The :download:`signed physical-side audit
<../validation/mage_footprint_term_budget_2026-10-07.json>` freezes
the maximum of these two terms over time in the original 24/64/64
pilot, separately for each hemisphere, real phase and total solution.
The correction uses the larger total scale. These scales span
8.14--30.25 microvolt/m. No phase, endpoint or time is averaged away.
The worst residuals for current-only, joint current/closed and balanced
refinement are respectively 0.021139%, 0.012404% and 0.010304%.
They are below the existing 0.1% residual limit. Nonmonotonicity alone
must not be presented as a proven persistent continuum line source.

Conversely, the individual physical-side state increments reach about
0.05--0.08%; their summed larger increments reach 0.150--0.158%.
A small cancelled jump cannot conceal that variation. These are
state-space changes, not independent diagnostic quadrature errors or
rigorous infinite-tail bounds. This audit records them separately and
does not award complete interface acceptance. No threshold, physical
law, interface constraint, smoothing or spectral cutoff was fitted to
produce a passing result.

Lower magnetic-field truncation is a demonstrated contributor
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Now vary only the lower boundary's magnetic reconstruction degree,
keeping its work quadrature at 6400 and the state space, magnetic
energy, upper boundary and input unchanged. The retained coefficients
of the new degree-4096 table agree with the degree-2048 table to
2.63e-12 in relative Frobenius norm. The following change therefore
isolates the added magnetic harmonics, not a changed physical current
or significant drift in its retained coefficients.

.. list-table:: Actual re-solves, maximum jump over time and longitude (nV/m)
   :header-rows: 1

   * - Lower field degree
     - Reference total
     - Response total
     - Correction
   * - 2048
     - 1.611124449
     - 2.263897842
     - 0.652797997
   * - 3072
     - 0.362791443
     - 0.382257202
     - 0.038029236
   * - 4096
     - 0.087704820
     - 0.088934134
     - 0.009000231
   * - 5120
     - 0.668795771
     - 0.724864139
     - 0.136654686

See the :download:`degree-3072 solve
<../validation/mage_sector_lower_field3072_2026-10-07.json>`,
:download:`degree-4096 solve
<../validation/mage_sector_lower_field4096_2026-10-07.json>` and
:download:`degree-5120 solve
<../validation/mage_sector_lower_field5120_2026-10-07.json>`.
The response defect decreases by about 25-fold at degree 4096 without changing any
equation or adding evolving degrees of freedom. This is much stronger
causal evidence than comparing unrelated fine and coarse simulations.
The next cutoff is worse, and is retained rather than selecting the
best result. The degree-4096/5120 retained coefficients agree to 5.85e-12
in relative Frobenius norm. The sequence does not establish monotone
pointwise convergence; its finite uncertainty is assessed below.
The field cutoff enters the assembled sheet work through the physical
current and electric boundary law. It therefore changes the evolved
coefficients, not just a plotted trace. The jump above is evaluated
analytically from the resulting coefficients; no zero-jump constraint
or post-solve correction is imposed. The extra harmonics are setup
accuracy for the magnetic reconstruction, not new dynamical states.
The steady initial response jump also decreases from 0.144 to
0.048 nV/m; it is not purely a startup or time-integrator issue.

The :download:`fixed-space physical-side budget
<../validation/mage_lower_field_trace_budget_2026-10-07.json>` retains
every time, hemisphere, signed phase and total. At degree 4096 the
largest residual is 0.000541% of the original frozen physical scale.
However, the sum of the larger last two physical-side changes is
0.014489%, still above the independent 0.01% uncertainty allowance.
Its residual-plus-uncertainty bound is 0.014792%, below 0.1%.
This first triplet establishes the source of a substantial numerical
error, not complete acceptance or an infinite-tail estimate.
The subsequent :download:`3072/4096/5120 physical-side budget
<../validation/mage_lower_field_fine_trace_budget_2026-10-07.json>`
does pass this control: uncertainty 0.003950% and residual plus
uncertainty 0.008014%. The contract allows nonmonotone changes within
its fixed finite budgets. No tolerance is relaxed to obtain this pass.

The upper-boundary experiment supplies a useful negative control.
At field degree 4096, quadrature 1024 gives a misleading response
jump of 5.820 nV/m. Orders 2048 and 4096 instead agree at 2.230981
nV/m; see the :download:`upper-field quadrature audit
<../validation/mage_sector_upper_field4096_quadrature_2026-10-07.json>`.
At upper degree 2048 the value is 2.268634 nV/m. The apparently large
upper-field effect was chiefly under-integration of the finer
representation, not a reason to alter the upper load law.

Re-solve the three state spaces with the corrected lower field
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :download:`corrected native sector replay
<../validation/mage_corrected_sector6_2026-10-07.json>` now uses the
degree-4096 lower field for all three current/closed-potential spaces:
24/64, 28/96 and 32/128. Caps remain at 64, upper potential at 192,
and H, upper work, prescribed incoming history and native clock are
unchanged. Recovering the stored finest form reproduces its full
trajectory to 2.52e-13 in relative magnetic-energy norm before any
space restriction is applied.

The response jumps are now **0.239768, 0.097409 and 0.088934 nV/m**.
Reference maxima are 0.194611, 0.070709 and 0.087705 nV/m: their
small last increment is not hidden behind the response or correction.
Correction maxima are 0.045157, 0.035522 and 0.009000 nV/m.
The earlier worsening response trend therefore depends substantially
on the underresolved boundary-field representation; it is not evidence
that the same behavior persists in the continuum model.

Both finite-area state-refinement paths retain passing increments:
0.184837% and 0.245035% at 2 degrees, and 0.074285% and 0.127004%
at 5 degrees. The largest measurement-quadrature uncertainty is
0.001064%, below its unchanged 0.01% allowance. The old baseline
equality check is retained as a measurement, but does not pass:
this experiment intentionally changes the lower field used by that
baseline. Its appropriate physical comparison is the separately
reported difference from the frozen original pilot, not relabelling
the changed state as a bit-identical reproduction.
The finest-to-original differences are 0.136660% and 0.109223% at
2 and 5 degrees, respectively, below the unchanged 0.5% allowance.

At field degree 4096, independent lower-work orders 3600/4800/6400
give response jumps 0.0889362/0.0889350/0.0889341 nV/m. Thus the
25-fold decrease is not the effect of under-integrating the new field.
An attempted order 9600 is explicitly rejected: the strongly graded
nodes round onto the singular interface in floating-point coordinates.
No coordinate shift, omitted node or replacement on-interface value
was introduced to bypass that restriction. The three representable
orders above provide the actual quadrature comparison.

These are targeted improvements to the diagnosed m=6 defect. They
do not transfer all prior volume and endpoint passes to a changed
trajectory, qualify every independent current-energy direction, or
enable the guarded production curved workflow. The finer volume-energy
experiment below is independent; these finite-area results must not be
silently transferred to its changed trajectories.

Combine boundary-field and magnetic-storage refinement
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The finer volume table is now complete: 128 radial Hermite panels,
magnetic degree 512, the same Green order 64 and source-order minimum
128. Its shared radial nodes are bit-identical to the old 64-panel
table. The retained radial/tangential coefficients differ relatively
by 3.26e-9/3.03e-9; increasing magnetic degree also increases the
polynomial-exact source quadrature minimum, which must not be concealed.

The :download:`degree-256, 128-panel energy re-solve
<../validation/mage_sector_energy_field256_P128_2026-10-07.json>`
truncates that table at degree 256. The
:download:`degree-512 counterpart
<../validation/mage_sector_energy_field512_P128_2026-10-07.json>`
keeps its full spectrum. Both use 128/192/12 radial-panel/angular/radial
energy quadrature. They change only H in the saved evolution: the
physical work and incoming drive are unchanged. Their maximum response
jumps, with the old lower boundary, are 0.358762 and 0.507457 nV/m.
The initial value remains 0.143722 nV/m, as expected: an equilibrium
depends on work and drive, not magnetic storage.

The radial comparison with the original includes both finer interpolation
and aligned energy integration. The separately reported quadrature tests
show that integration of the old interpolant alone is not a cure.
The :download:`matched coarse replay
<../validation/mage_sector_energy_field256_P64_matched_2026-10-07.json>`
now isolates interpolation: use every second radius of the same fine
table, the same degree 256, source coefficients and 128/192/12 energy
quadrature. Its response jump is 2.208721 nV/m, versus 0.358762 nV/m
with all radii. Only the radial interpolant changes. In contrast, the
256-to-512 comparison above uses the same radial nodes, source table and
energy quadrature. Its energy increment is positive to eigensolver
roundoff: relative eigenvalues range from -1.02e-12 to 0.00215426,
consistent with adding orthogonal poloidal harmonics.

Repeat the matched radial experiment with the already corrected
degree-4096 lower boundary: the :download:`64-panel interpolant replay
<../validation/mage_combined_lower4096_energy256_P64_matched_2026-10-07.json>`
gives 0.085337 nV/m, versus 0.047897 nV/m for 128 panels. Thus the
storage error remains visible with the boundary error reduced, although
their effects are not additive. This is a two-level causal comparison,
not a completed three-level radial-interpolation uncertainty budget.

Most importantly, re-solve with **both** the degree-4096 lower field
and the refined energy. The :download:`combined degree-256 energy case
<../validation/mage_combined_lower4096_energy256_P128_2026-10-07.json>`
and :download:`combined degree-512 case
<../validation/mage_combined_lower4096_energy512_P128_2026-10-07.json>`
give maximum response jumps 0.0478970 and 0.0478974 nV/m, respectively.
Both are close to their steady initial value of 0.0478963 nV/m.
The maximum reference jumps are 0.0407694 and 0.0406045 nV/m;
correction maxima are 0.00885339 and 0.00885319 nV/m.

Thus the jointly refined solve preserves and improves the reduction;
the larger dynamic excess is largely removed. This is not a new
physical boundary condition or extra evolving state. The tests identify
interacting numerical approximations in the boundary field and magnetic
storage. Their effects on a trajectory need not add linearly: changing
H changes the propagation of the boundary-work perturbation too.

Do not select the degree-4096 minimum as the final error. With the
**same** refined degree-512/P128 energy at all three lower cutoffs,
the results are:

.. list-table:: Jointly corrected re-solves, maximum jump (nV/m)
   :header-rows: 1

   * - Lower field degree
     - Reference total
     - Response total
     - Correction
   * - 3072
     - 0.104321
     - 0.119248
     - 0.015402
   * - 4096
     - 0.040605
     - 0.047897
     - 0.008853
   * - 5120
     - 0.120780
     - 0.150429
     - 0.029686

The :download:`common-energy cutoff budget
<../validation/mage_combined_field_trace_budget_2026-10-07.json>`
checks bit-identical energy matrices and clocks, and independently
retains both signed physical sides. On the original frozen scales,
the historical ``uncertainty`` value is **0.001174%**, below 0.01%;
adding the final residual gives **0.002022%**, below 0.1%.
The archived report records a pass of those numerical comparisons
at every retained hemisphere, phase and time. However, these are
**re-solved assembly increments**, not fixed-history diagnostic
uncertainty. This distinction was corrected in the later audit and
also applies here: the historical label does not award an interface
pass. Qualify the resolved observables and the final-history equation
checks separately. Do not pursue ever higher cutoffs merely to
select a zero-looking plotted jump.

The finest retained response is about 15 times smaller than the
original. No upper load, interface condition, smoothing, extra state
or acceptance threshold has been introduced. All changes concern
precomputed magnetic reconstruction and storage; their accuracy does
not increase the size of the time-evolution state. The complete
updated-history endpoint/interface/volume and workflow gates remain
unaccepted. In particular, good numerical evidence here does not
establish the inertia-free physical timescale regime.

The :download:`current diagnostic driver bundle
<../validation/mage_footprint_causal_drivers_2026-10-07.tar.gz>` is
included in the repository's validation record, rather than relying
on temporary source paths. Extract it into a scratch directory and
run from the repository root with the commands and hashes in the
:download:`causal review
<../validation/mage_footprint_causal_review_2026-10-07.json>`.
The larger table/source archives remain local; the complete G6
archive and workflow gate is still unaccepted.

.. _gap-corrected-energy-refinement:

2026-10-08: separate physical terms expose storage error
-------------------------------------------------------------

The small interface residual is not, by itself, an error estimate.
The :download:`combined three-control form budget
<../validation/mage_corrected_form_budget_2026-10-08.json>` re-solves
both total histories on one fixed current/closed/cap/upper state
(32/128/64/192, both real m=6 phases). Every refinement family ends
at exactly the same saved physical terms. The incoming native data,
held-input clock, initial equilibria, boundary laws and original
physical scales are unchanged. Hall and Pedersen contributions are
retained separately before taking their sum.

For the radial control, use every fourth, second or all nodes of the
same 128-panel, degree-512 Green table. Thus the source quadrature,
Green coefficients at shared nodes and magnetic cutoff are identical.
The lower boundary has degree 5120 with work quadrature 6400 throughout.
Energy quadrature is fixed at 128/192/12; this comparison changes the
cubic Hermite interpolant, not how accurately its energy is integrated.

.. list-table:: Matched radial interpolation re-solves
   :header-rows: 1

   * - Radial panels
     - Reference jump (nV/m)
     - Response jump (nV/m)
     - Correction jump (nV/m)
   * - 32
     - 8.23077
     - 10.20414
     - 1.97338
   * - 64
     - 1.02780
     - 1.27000
     - 0.24222
   * - 128
     - 0.12078
     - 0.15043
     - 0.02969

This is strong evidence of a radial interpolation error in the finite
assembly. It is not proof that the final physical fields are accurate.
The last radial step alone changes the separately retained interface
terms by up to 0.588501% on the frozen scales. The required two-step
uncertainty is 4.070663%, not the much smaller residual.

The independent energy-field cutoffs 128/256/512, all using the same
128-panel table, give response jumps 0.139145/0.138915/0.150429 nV/m.
Despite those similar residuals, their physical-side uncertainty is
0.026282%, also above the 0.01% allowance. The lower-field cutoff
control passes with 0.001174% uncertainty. Together the three controls
give **4.094323% uncertainty: this combined check fails**. No scale,
limit, initial state, interface condition or smoothing has been changed
to turn it into a pass.

Nested state refinement with this corrected assembly is independently
recorded in the :download:`combined state-space re-solves
<../validation/mage_combined_nested_sector6_2026-10-08.json>`.
Current/closed degrees 24/64, 28/96 and 32/128 use the same refined
energy and boundary work before restricting to each nested space.
The last two finite-area increments are 0.055291%/0.077033% at
2 degrees and 0.033390%/0.044029% at 5 degrees. Both pass; measurement
uncertainty is at most 0.000043%. However, the finest solution differs
from the original pilot by 0.675076% at 2 degrees, exceeding the
declared 0.5% pilot-to-fine allowance. The 5-degree difference,
0.377162%, passes. The old pilot is not silently relabelled as an
accurate baseline, and the m=6 result does not qualify other sectors.

An independent :download:`Green-quadrature check at table nodes
<../validation/mage_corrected_green_accuracy_2026-10-08.json>` uses
the actual corrected current coefficients at all 21 times and both
total states. Direct Green order 64 reproduces the table to roundoff;
orders 96 and 128 change the sampled regular-current poloidal fields
by about 0.00112%. This is a seven-radius field check, not an operator
norm, derivative, energy or whole-model qualification.

The interpolation investigation adds an explicit quintic Hermite
option alongside the unchanged cubic default. It uses the same
tabulated radial flux and its known derivative at three nearby nodes.
Both magnetic components come from that one flux and its analytic
derivative: divergence, continuity and the endpoint normal condition
are preserved. It adds no evolving coordinates, filtering, energy
regularization or physical boundary law. Exact polynomial fluxes,
off-node nonpolynomial convergence and an independently integrated
oscillatory energy test pass with NumPy and JAX. Native re-solves and
direct off-node Green comparisons are required before selecting it.

The :download:`direct off-node comparison
<../validation/mage_offnode_interpolation_2026-10-08.json>` has now
finished. It retains both total histories and all 21 times at seven
preselected off-table radii. With 128 panels, quintic interpolation
reduces the error at several interior radii, but the maximum remains
0.063433%, versus 0.063856% for cubic interpolation. Both maxima occur
in the final radial interval near the upper boundary. The direct
Green-order 96-to-128 increment is only 0.00006335% on these scales.
Thus higher polynomial order alone is not demonstrated to resolve the
upper-endpoint behavior. Do not present the optional quintic evaluator
as a fully validated replacement or infer uniform accuracy from its
analytic tests.

The native energy re-solves are also complete. With the same degree-5120
lower work, :download:`quintic radial refinement
<../validation/mage_quintic_energy_budget_2026-10-08.json>` gives maximum
response jumps 1.376104/0.285681/0.167615 nV/m at 32/64/128 panels.
More importantly, the physical-side increments decrease from
0.685159% to 0.080285%, versus 4.070663% to 0.588501% for cubic
interpolation. Thus higher order is a useful accuracy improvement at
fixed table size, not merely a favorable residual cancellation.
It is nevertheless **not enough**: its two-increment uncertainty is
0.685159%, above 0.01%, and even its last increment exceeds that
allowance. The cubic default and guarded production workflow remain
unchanged. The :download:`budget driver
<../validation/mage_quintic_budget_driver_2026-10-08.tar.gz>` supplements
the source archive below; the reports retain input and output hashes.

Separately, the original full-history common-field flux refinement
at orders 32/48/64 has finished. The
:download:`unified volume flux budget
<../validation/mage_unified_volume_flux_budget_2026-10-08.json>`
passes Faraday, Ampere, divergence and ideality at all named probes
and rate samples under that control. Faraday's residual is 0.000607%,
uncertainty 0.007492% and combined bound 0.008096%. These are results
for the unchanged original history, not the corrected sector's new
trajectory. Direct-field endpoint and volume checks of that corrected
trajectory are separate unfinished audits. The ordinary curved
simulation remains guarded.

On the original history, the previously failing pair-5 endpoint has
also been extended to flux order 192. The
:download:`128/160/192 endpoint budget
<../validation/mage_endpoint5_flux_budget_2026-10-08.json>` retains
the same pilot scales, coordinates, load histories and all rate sides.
Its residual falls to 0.004205%, but uncertainty remains 0.030223%,
above the 0.01% allowance. The combined bound is 0.034290%.
This is a failed uncertainty check, not a full boundary pass. Earlier
reports include other probes; selecting their same named pair 5 does
not qualify those other probes or transfer results to a different
history.

The :download:`source and driver archive
<../validation/mage_energy_interpolation_sources_2026-10-08.tar.gz>`
retains the interpolation, export and acceptance implementations,
their tests and the one-off refinement drivers. The focused NumPy/JAX
suite passed 71 tests. These software checks do not supersede the
failed physical accuracy budgets above.

.. _gap-logarithmic-interpolation-audit:

2026-10-08: error classification and an independent endpoint benchmark
----------------------------------------------------------------------

The :download:`comparison audit
<../validation/gap_error_classification_2026-10-08.json>` distinguishes
re-solved assembly sensitivity from fixed-history diagnostic error.
For the cubic and quintic radial studies, the analytic footprint
observer is unchanged. Evaluating it on the difference of the solved
states reproduces the difference of the saved physical terms to about
1.5e-14 relative to their total-field scale. Thus those increments
arise from the changed solution, not a less accurate evaluation of
one frozen solution. The older strict checks remain failed in their
original reports. This is a correction of interpretation, not a new
observable pass or an increase in any acceptance allowance. Pair 5's
fixed-history diagnostic uncertainty and the original pilot's 2-degree
observable failure remain genuine failures of their respective checks.

The new ``check_radial_interpolation.py`` runs a small, independent
benchmark without MAGE data. Let d=R-a, x=(r-a)/d, y=1-x, and choose

.. math::

   S=d^2\bigl[x y^2\log y+cxy\bigr],\qquad c\in\{0,1\},
   \quad B_r={\ell(\ell+1)S\over r^2},\qquad B_{cf}={S'\over r}.

The c=0 case has zero endpoint slopes; c=1 also exercises nonzero
boundary tangential fields. Both have exactly zero normal traces.
The original current follows analytically from radial Ampere:

.. math::

   \mu_0 r j_{df}=S''-{\ell(\ell+1)S\over r^2}.

The same nested tables are populated either from the analytic field
or from the actual Green integrator. Evaluate cubic and quintic
interpolants on fixed independent probes and integrate their energies
with separate orders 12/24/48. No probe, scale, source, endpoint or
boundary condition changes with resolution. The endpoint limits are
evaluated analytically, without an epsilon shift.

The :download:`degree-8 benchmark
<../validation/logarithmic_radial_interpolation_2026-10-08.json>` gives,
for c=0 and 128 panels:

.. list-table:: Different error measures must remain separate
   :header-rows: 1

   * - Interpolation
     - Worst B_cf error (% of fixed scale)
     - Absolute relative energy error
   * - Cubic
     - 0.007423%
     - 1.41e-8
   * - Quintic
     - 0.016489%
     - 5.93e-10

Exact-node and Green-node results agree closely; the maximum Green
node error is 3.11e-14 T in this manufactured normalization. Hence
the endpoint limitation persists even with effectively exact samples.
Quintic interpolation is not uniformly better for the logarithmic
field, despite its much better integrated energy. This does not mean
that either table is non-solenoidal: both use one flux polynomial
and its analytic derivative.

The :download:`degree-512, Green-order-64 benchmark
<../validation/logarithmic_radial_interpolation_L512_2026-10-08.json>`
isolates a second problem. At 128 panels its c=0 B_cf errors are
0.167590% (cubic) and 0.243105% (quintic), with their largest errors
near r=1.13 rather than the upper endpoint. Merely refining the table
does not resolve inaccurate input samples. Raising only the Green
order to 128 in the :download:`matched experiment
<../validation/logarithmic_radial_interpolation_L512_G128_2026-10-08.json>`
recovers the exact-sample interpolation errors, 0.007423%/0.016489%,
and moves the worst error back near the upper endpoint. The
:download:`order-192 check
<../validation/logarithmic_radial_interpolation_L512_G192_2026-10-08.json>`
retains an additional independent Green refinement. The relative
importance of these errors in the native history must still be
measured; a single-harmonic manufactured source does not certify
every dipole-current direction.

An independent energy identity
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For N=ell(ell+1), integration by parts gives

.. math::

   \int_a^R\left[(S')^2+{NS^2\over r^2}\right]dr
   =-\mu_0\int_a^R r j_{df}S\,dr+[SS']_a^R.

The boundary term vanishes here because S(a)=S(R)=0, not because
all magnetic fields have zero boundary work. Multiplying by
N times the angular norm of Y, divided by mu0, gives twice the
magnetic energy. The benchmark separately evaluates the squared-field
integral and work of the **original analytic current** against the
interpolated flux. Inferring a new current from the same interpolant
would make the identity circular and is deliberately not done.

The analytic energy and source-work references agree to quadrature
accuracy; both interpolated integrals converge to that reference.
A negative control changes only the tangential magnetic component
and is detected by the identity. The integration-by-parts expression
is also checked symbolically, retaining its boundary term. This is
a check of the zero-normal radial poloidal problem, not a replacement
for the full native energy matrix or a proof covering singular sheet
sources without their distributional contributions.

Reproduce the complete benchmark, including exact/Green sample paths,
both endpoint-slope cases, radial refinements and energy quadratures::

   python -m scripts.tools.check_radial_interpolation \
       --output logarithmic_radial_interpolation.json
   python -m scripts.tools.check_radial_interpolation \
       --harmonic-degree 512 --green-order 128 \
       --output logarithmic_radial_interpolation_L512_G128.json

This keeps the diagnostic sequence in one ordinary script rather than
introducing new model objects or an orchestration framework. The
native 256-panel/order-64 table has also completed, but its greater
radial density is not a qualification of its Green quadrature. No
production method or physical equation is changed by this audit.

The :download:`review and reproduction manifest
<../validation/gap_interpolation_review_2026-10-08.json>` records the
commands, artifact hashes and remaining checks. The
:download:`source archive
<../validation/gap_interpolation_audit_sources_2026-10-08.tar.gz>` retains
the benchmark, acceptance-label changes, tests and comparison driver.
The focused checks passed 82 NumPy/JAX tests and two symbolic identities;
the full package suites were not rerun in this audit. The corrected
history's :download:`order-64 endpoint evaluation
<../validation/mage_corrected_sector6_endpoints_F64_2026-10-08.json>`
has also finished, but has no completed independent-refinement budget
yet. The corrected-history volume evaluation remains in progress.

.. _gap-native-radial-energy:

2026-10-08: native radial energy and source consistency
-------------------------------------------------------

The completed 256-panel Green table now supplies an actual re-solved
history, not just a finer evaluation of the old trajectory. The
:download:`radial-energy comparison
<../validation/mage_radial_energy_increment_2026-10-08.json>` keeps
current/closed/cap/upper degrees 32/128/64/192, both real m=6 phases,
the degree-512 poloidal field, lower cutoff 5120, original MAGE input,
both loads and held-input clock fixed. Cubic interpolation remains
the default. No source-energy substitution or extra state is used.

Only the poloidal energy changes. Reuse the unchanged potential and
toroidal forms and integrate the exact algebraic difference

.. math::

   \Delta(B^T B)=\Delta B^T B+B^T\Delta B+\Delta B^T\Delta B.

Here B includes both sheet families, so their cross terms with the
changed volume-current field remain present. Fourier symmetry reuses
one phase's energy block without deleting the other evolved phase.
An independent full-vector NumPy/JAX test checks this identity and
detects the error from retaining only changed-field self-energy.
The native shortcut reproduces the previously saved full P64-to-P128
reassembly to 8.1e-10 in the saved current-energy operator norm.
Re-solving that control changes the physical interface terms by only
5.93e-10 on their frozen scales, so the matrix comparison does not
conceal a large amplified error in the measured field.
Orders 4/8/12 on 256 energy panels independently refine this update.
The last physical-side quadrature increment is 9.2e-11 on the frozen
scales. Replaying the unchanged baseline reproduces its history to
2.7e-13 in relative magnetic-energy norm.

.. list-table:: Consistent channels across native radial refinements
   :header-rows: 1

   * - Table panels
     - Reference jump (nV/m)
     - Total-response jump (nV/m)
     - Correction jump (nV/m)
   * - 32
     - 8.23077
     - 10.20414
     - 1.97338
   * - 64
     - 1.02780
     - 1.27000
     - 0.24222
   * - 128
     - 0.12078
     - 0.15043
     - 0.02969
   * - 256
     - 0.11821
     - 0.14077
     - 0.02867

The larger result is the decrease in successive **separate physical
terms**: 4.070663%, 0.588501%, 0.057023% on the original pilot scales.
These are re-solved assembly sensitivities, not fixed-history diagnostic
uncertainties. The initial equilibrium terms change by only 1.3e-15 V/m;
the measurable change is dynamic. The tiny jump itself nearly plateaus.
Its largest scaled residual is not monotone, so this is neither a proof
of a zero limiting jump nor a newly assigned interface pass.

The :download:`independent source-energy check
<../validation/mage_radial_source_energy_2026-10-08.json>` tests all 42
saved total-state fields and 54 nonstationary held-input rate fields.
Only rates on the initial constant-input equilibrium interval are
excluded, by their physical interval rather than a numerical cutoff.
The current is projected from its prescribed formula at degree 512,
never inferred from the magnetic interpolant. For zero-normal poloidal
fields, the harmonic identity is

.. math::

   {1\over\mu_0}\int b_i\cdot b_j\,dV
   =-\sum_{\ell m}\|Y_{\ell m}\|^2
     \int_a^R r^3 j_{df,i,\ell m} B_{r,j,\ell m}\,dr.

Normalize each named field by its saved regular-current magnetic norm.
The largest Gram-entry discrepancy falls through
1.31e-6, 1.11e-7, 7.90e-9 and 4.92e-10 at 32/64/128/256 panels.
At the finest table, the order-8-to-12 change is 1.53e-16 in field
energy and 2.78e-14 in the independent source pairing. Retain its small
antisymmetric part rather than forcing symmetry. This supports the
native radial representation along those fields; it does not qualify
every current direction, the angular tail, or sheet-source energies.
The manufactured degree-512 Green-order warning therefore must not be
presented as a measured error of the same size in this native history.

The :download:`finite-area observer comparison
<../validation/mage_radial_observables_2026-10-08.json>` retains both
hemispheres, real phases, loads, all times, all five fields, and the
original 2-degree/5-degree scales and allowances. It reuses the same
observer for the 64/128/256-panel histories. The
2-degree increments are 0.815000% and 0.075794%; the 5-degree increments
are 0.354315% and 0.032884%. Each last step passes the 0.25% allowance,
but its preceding step fails: this is not yet two successive passing
increments. Observer quadrature passes its separate budget. The
original pilot differs from the finest history by 0.747505% at
2 degrees (fails its 0.5% allowance) and 0.408652% at 5 degrees
(passes). Neither scale nor criterion has been reset. The
:download:`review and reproducibility record
<../validation/mage_radial_energy_review_2026-10-08.json>` records its
outcome, including the original-pilot comparison, without replacing
earlier failures. The :download:`focused source archive
<../validation/mage_radial_energy_sources_2026-10-08.tar.gz>` retains
the drivers, numerical dependencies and updated tests.

The 84 focused NumPy/JAX tests pass; full package suites were not rerun.
The corrected 128-panel history's endpoint flux orders 96 and 128 and
order-64 volume audit remain separate running checks. The new energy
history does not inherit their eventual passes. Production curved
Simulation remains guarded, and the physical inertia-free timescale
qualification is unchanged.
One further radial refinement is now running: compute only the 256
missing nodes of the 512-panel table and reuse all 257 existing nodes
exactly. This adds no dynamical state or higher spherical-harmonic
degree. An independent NumPy/JAX test verifies that reusing parent
nodes reproduces a complete fine calculation bit for bit. The ordinary
NPZ output compresses exact Fourier zeros on disk without changing
its arrays or format. No result is claimed until this table and its
subsequent energy/observable checks finish.

.. _gap-radial-endpoint-followup:

2026-10-08: radial convergence and independent interface checks
---------------------------------------------------------------

The 512-panel table and re-solves have now finished. The
:download:`completed review
<../validation/mage_radial_P512_review_2026-10-08.json>` retains the
same equations, state space, field degree, original source/Green
quadratures, input, clocks and scales. It checks energy integration
orders 4/8/12, including the unchanged sheets' cross terms. The
previous 256-panel energy increment is recovered within 1.32e-10
in the scaled current-energy operator norm. The integration-order
change in the separate physical interface terms is 5.26e-11 on
their frozen scales. Neither is a bound on untested angular tails.

.. list-table:: Radial re-solves, finite-area observable increments
   :header-rows: 1

   * - Half-width
     - 128 to 256 panels
     - 256 to 512 panels
     - Unchanged increment allowance
   * - 2 degrees
     - 0.075794%
     - 0.005317%
     - 0.25%
   * - 5 degrees
     - 0.032884%
     - 0.002305%
     - 0.25%

Both successive increments and independent measurement quadrature
pass. Stop refining this radial observable criterion. The original
pilot still differs from the finest case by 0.752587% at 2 degrees
and 0.410860% at 5 degrees: the first fails its separate 0.5%
allowance. This study concerns m=6, not all native longitude sectors.
The :download:`as-executed sources
<../validation/mage_radial_P512_sources_2026-10-08.tar.gz>` accompany
the completed review. No 1024-panel run is needed for this criterion.

Endpoint normal Faraday on the corrected P128 history
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The three direct-field evaluations at flux orders 64/96/128 now
finish on the same corrected 128-panel trajectory, preserving nine
endpoint pairs, all 30 rate samples, both totals and their correction.
The :download:`fixed-history flux budget
<../validation/mage_corrected_sector6_endpoint_flux_budget_2026-10-08.json>`
passes all 1,620 endpoint/time/state measurements. Its maximum scaled
residual is 0.002830%, estimated uncertainty 0.003704%, and their
pointwise sum has maximum 0.004019%. The respective limits remain
0.1% for the sum and 0.01% for uncertainty. Scales are frozen at
the first order-64 evaluation of this same history, as required by
the endpoint tool; they are not a rescaling of the earlier full-history
pair-5 failure. That failure remains recorded separately.

Only the flux integration control is qualified here. Surface/image
quadratures, differentiation, magnetic continuation and potential
integration need their own combined assessment at one final evaluator.
This is normal Faraday, not the other endpoint's mapped-electric law.
The 128-panel volume audit remains unfinished. None of these results
is automatically transferred to the 512-panel candidate.

Current and potential state-space cross-check
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :download:`nine independent re-solves
<../validation/mage_interface_state_crosscheck_2026-10-08.json>` use
one fixed 512-panel energy and lower-field cutoff 5120. Caps remain
degree 64 and the upper potential degree 192. Restrict the physical
energy/work forms by Galerkin projection, not a principal block of
the evolution generator. Replaying the full state reproduces its
history to 1.99e-13 in relative magnetic-energy norm.

.. list-table:: Maximum total-response footprint jump (nV/m)
   :header-rows: 1

   * - Current degree
     - Closed degree 64
     - Closed degree 96
     - Closed degree 128
   * - 24
     - 0.271764
     - 0.084400
     - 0.140849
   * - 28
     - 0.272035
     - 0.084378
     - 0.143963
   * - 32
     - 0.272659
     - 0.084316
     - 0.169635

Increasing the closed-potential degree alone is not a demonstrated
cure. At fixed closed degree 128, the separate physical-side changes
under current refinement are 0.007945% and 0.014198% on the original
interface scales. At fixed current degree 32, closed-potential
refinement gives 0.001870% and 0.000842%. These are state-space
sensitivities, not uncertainty of the exact analytic jump observer.
The initial 32/128 response jump is already 0.092143 nV/m, while
the maximum is 0.169635 nV/m: neither the steady nor dynamic defect
is silently removed. No zero-jump constraint or fitted correction
is imposed, and no best-looking state is selected as the solution.

For a fixed footprint, distributional surface Faraday contains

.. math::

   (\operatorname{curl}_S E)_r^{\rm singular}
   ={[E_\phi]\over a}\,\delta(\theta-\theta_c).

Off-interface derivatives alone cannot test this contribution.
An independent manufactured test sets sin(theta)*E_phi to a step,
whose classical curl is zero on each side, and checks the entire
nonzero line contribution through integration by parts. It exercises
both hemispheres, real Fourier phases and history columns.
Passing finite-width weak tests qualifies those resolved tests,
not prove an identically zero jump or a complete weak residual norm.

The footprint tool now accepts explicitly indexed sector Green tables
and rejects missing nonzero history currents. Compact and expanded
tables reproduce identical tests. Fixed history columns are composed
with the boundary operator once, reusing their harmonic coefficients
instead of repeating that projection at every grid batch. No state,
magnetic field, input or boundary law is changed by this optimization.
The actual P512 history is exported with exact held-input rates.
The :download:`completed fixed-history weak-footprint budget
<../validation/mage_P512_sector6_footprint_budget_2026-10-08.json>`
checks normal degrees 1024/2048/4096 and electric quadrature orders
256/512/1024. Before reusing the original pilot's m=6 scales, it
verifies the physical metadata, clocks and exact m=6 projection of
both input histories. No full-history result or input hash is assigned
to this sector-only trajectory. All 720 measurements pass: four
hemisphere/phase tests, 30 samples including both knot-rate limits,
three states and two widths. The sign-flipped negative control fails.

.. list-table:: P512 weak-footprint diagnostic budget, percent of frozen scale
   :header-rows: 1

   * - Half-width
     - Maximum residual
     - Maximum estimated uncertainty
     - Maximum pointwise sum
   * - 2 degrees
     - 0.000002378%
     - 0.000534443%
     - 0.000536735%
   * - 5 degrees
     - 0.000000107%
     - 0.000010381%
     - 0.000010465%

The unchanged limits are 0.1% for residual plus uncertainty and 0.01%
for uncertainty alone. This qualifies the two tested controls, not
normal-source projection quadrature, current boundary-field cutoff,
other sectors, volume equations or a complete weak norm.

For these particular normalized bump/Fourier tests, the signed line
term is

.. math::

   {\pi\sin\theta_c\over
      4a\int w(\theta)\sin\theta\,d\theta}
      [E_\phi]_{\cos6\phi\;\mathrm{or}\;\sin6\phi},
   \qquad w=(1-\xi^2)^3.

It is already included by integration by parts and is never added
to or subtracted from the measured weak curl. Separately evaluated,
its maximum is 0.483848% of the 2-degree scale and 0.223758% of the
5-degree scale. The small total residual therefore involves substantial
cancellation with nonsingular terms. The component alone is not a
new acceptance gate, but the cancellation means that these passing
averages cannot settle the unresolved limiting interface condition.
The analytic jump and its nonmonotone state-space refinement remain
explicit failures to establish pointwise convergence.

The :download:`combined follow-up review
<../validation/mage_interface_followup_review_2026-10-08.json>` and
:download:`as-executed sources
<../validation/mage_interface_followup_sources_2026-10-08.tar.gz>`
retain these scopes separately from the P128 endpoint result.
The 114 focused numerical tests and three independent symbolic tests
pass, together with Ruff and strict Sphinx. Full suites were not rerun.
The P128 direct-volume calculation remains unfinished; even a pass
there cannot be transferred to P512. Production curved Simulation
remains disabled, with no change to physical equations or acceptance
limits.

.. _gap-interface-domain-audit:

2026-10-08: isolate cap resolution and test Maxwell-matched spaces
--------------------------------------------------------------------------------

The electric transmission condition is not optional. For a fixed
interface, a piecewise electric field contributes
:math:`n_\Sigma\times[E]\,\delta_\Sigma` to its curl. The retained
magnetic rate has no matching surface delta. Consequently its
coefficient must vanish. At each ionospheric footprint the sheet law
expresses this necessary condition directly in magnetic coordinates:

.. math::

   C_R x=[E_\phi]
     ={\eta_H h_r[B_\phi]
        -\eta_P[\nabla_\Omega u\cdot\widehat\theta]\over\mu_0}=0.

Here the subscript R identifies the fixed resistance law, not the
outer radius. There are four real conditions in the m=6 sector:
two footprints and two longitude phases. Their coefficients come
from the physical load and analytic magnetic traces, not a fit to
a computed solution. The two loads have different Hall/Pedersen
ratios and therefore different conditions.

First hold current degree 32, closed-potential degree 128, the P512
energy, boundary fields, input and clocks fixed. Vary only the cap
degree by true Galerkin restriction of the energy/work forms:

.. list-table:: Unconstrained cap-only re-solves
   :header-rows: 1

   * - Cap degree
     - Maximum reference jump, nV/m
     - Maximum response jump, nV/m
   * - 16
     - 6.91548
     - 6.00313
   * - 24
     - 3.07433
     - 1.90710
   * - 32
     - 0.583251
     - 0.562808
   * - 48
     - 0.181616
     - 0.202376
   * - 64
     - 0.140479
     - 0.169635

The degree-16-to-64 history difference is at most 1.88e-8 in
relative magnetic-energy norm. The trace is much more sensitive
than that bulk norm; good energy convergence does not control it.
This supports a cap-representation contribution, not an established
zero limiting jump or a complete account of the remaining error.

An alternative approximation now uses columns P spanning ker(C_R):

.. math::

   x=P y,\qquad
   P^T H P\,\dot y=P^T W P\,y+P^T F.

Both trial and test spaces are transformed. All four physical
conditions are retained, without an SVD cutoff, penalty, smoothing,
new current state or post-step correction. QR in magnetic-energy
coordinates avoids poorly scaled elimination. With z=L^T x and
an orthonormal kernel basis N, the executable sequence is simply
``A = N.T @ W @ N``, ``f = N.T @ drive``, equilibrium, and the
same exact held-input evolution. These W and drive arrays are in
energy coordinates. The original physical energy law is preserved:

.. math::

   {d\over dt}{x^T H x\over2}=x^T W x+x^T F.

The original, unreduced weak residual is also measured. In energy
coordinates it lies in the four removed test directions and does
no work on z. It is not silently declared zero. Its maximum is
about 4.04e-8 of the boundary-work/forcing scale at cap degree 64;
nested cap degrees 32/48/64 decrease that quantity. A small residual
in this metric is not a bound on a spatial Faraday norm. The physical
energy balance has a relative defect below 8.8e-16 for both loads.

At degree 64, the response analytic jump is below 7e-7 nV/m and the
reference below 2.2e-6 nV/m, at numerical cancellation level. The
history changes by at most 1.98e-11 in relative magnetic-energy norm.
These algebraic facts alone would not validate the candidate.
Independent direct evaluation of the actual sheet law on both sides
gives the following maximum E_phi differences at the initial state
and the original peak-jump time, retaining both loads and footprints:

.. list-table:: Direct one-sided differences, nV/m
   :header-rows: 1

   * - Angular distance from the footprint, radians
     - Original space
     - Maxwell-matched space
   * - 1e-7
     - 0.0700371
     - 0.0346092
   * - 1e-8
     - 0.113512
     - 0.0142423
   * - 1e-9
     - 0.149325
     - 0.00606966
   * - 1e-10
     - 0.162908
     - 0.00212621

The matched differences decrease toward their zero analytic limit;
the original differences approach the nonzero jump. These distances
are diagnostic trace evaluations, not simulation grid spacings or
displacements of the physical interface.

The matched cap-degree 32/48/64 spaces also converge for the declared
finite-area fields. The two 2-degree increments are 0.0009353% and
0.0001821%; the 5-degree increments are 0.00006092% and 0.000009686%.
Both satisfy the unchanged 0.25% increment allowance. Measurement
uncertainty is 0.0007425% and 0.0000001196%, respectively, below 0.01%.
These are cap-space checks on the same approximation of the physical
forms, not bounds on all reconstruction controls. The old-pilot
2-degree discrepancy remains about 0.753%; it is not repaired by
enforcing the interface condition. The raw observer's ``baseline_pass``
uses its stricter 0.01% reproduction criterion, not the 0.5% release
comparison allowance; do not confuse these distinct tests.

The independent shrinking-band experiment is deliberately less
reassuring. It retains bands of half-width 2, 0.1, 0.005, 0.00025
and 0.0000125 degrees, electric quadratures 32/64/128 and normal
cutoffs 2048/4096. The jump is removed, but substantial narrow-scale
residuals remain, including at the initial equilibrium. Dynamic
normal-tail uncertainty also becomes important. Thus the residual
is not solely time integration or the unmatched electric delta.
No tiny-width acceptance threshold is invented, and none of the
older history's passes transfers to this candidate.

The :download:`interface-domain review
<../validation/mage_interface_domain_review_2026-10-08.json>` records
the numerical results separately, including nested trial spaces,
direct trace limits, energy balance and signed narrow-band tests.
The :download:`reproduction sources
<../validation/mage_interface_domain_reproduction_2026-10-08.tar.gz>`
include the corrected final console-summary print; the numerical
outputs were saved before that print error. The original executed
sources remain archived and hashed in the review. These are fixed-load, zero-wind
experiments, not a prescription for projecting an initial state
after a load switch. A changing load or wind would require its
actual time-dependent or affine domain treatment while preserving
magnetic continuity. Production curved Simulation remains disabled.

The history diagnostic now supports shared or explicitly load-specific
state forcing. This is necessary because the same physical incoming
data has different coordinate maps in the two trial spaces. Its
manufactured two-interval test verifies each exact left/right rate
without differencing states or changing the physical input. All 51
focused NumPy fallback tests pass; full suites were not rerun.

.. _gap-boundary-potential-lifting:

Boundary-potential lifting: cancellation and dynamic energy
-----------------------------------------------------------

This is a new finite approximation of the same continuum equations,
not a production release or a transfer of earlier validation passes.
It isolates a substantial representation problem without adding
magnetospheric physics, damping, or independent physical variables.

Let the zero-normal current reconstruction have boundary traces

.. math::

   b_J|_I=T_I(j)+\nabla_\Omega(P_Ij),\qquad
   b_J|_M=T_M(j)+\nabla_\Omega(P_Mj).

The two independent magnetic-potential coordinates can instead be
written

.. math::

   u=\widetilde u+P_Ij,\qquad v=\widetilde v+P_Mj.

Thus the sheet current and upper traction become

.. math::

   K={\widehat r\times(T_I(j)-\nabla_\Omega\widetilde u)\over\mu_0},
   \qquad
   g={-\widehat r\times(T_M(j)-\nabla_\Omega\widetilde v)\over\mu_0}.

This combines exactly cancelling boundary gradients before evaluating
the electric laws. It does **not** remove their magnetic field or energy.
The added field is the harmonic continuation of the two potential
traces. It changes neither the volume curl nor the field-aligned current.
In a complete trace space this is invertible. In the finite regional
space it changes the magnetic trial functions, so it requires a new
solve, not a relabelling of an old history.

The potential/current mixed energy is essential. If :math:`H_P` is
the two-trace potential metric and :math:`P=(P_I,P_M)^T`, then

.. math::

   H_{jj}^{\rm lifted}=H_{jj}+P^TH_PP,
   \qquad H_{uj}^{\rm lifted}=P_u^T(H_PP)_I,
   \qquad H_{vj}^{\rm lifted}=P_v^T(H_PP)_M.

Both transpose blocks are retained. The old current field is orthogonal
to potential fields because it is solenoidal with zero normal trace.
The implementation tests this coordinate algebra against full matrix
congruence in a complete finite SH space; it also checks both signs
in the boundary-current formulas. This algebra test is not a native
convergence test.

The native m=6 steady experiment retains the same 32/128/64/192
current/closed/cap/upper degrees, reference input and two loads. At
equilibrium the energy metric does not enter :math:`Wx+f=0`, which
isolates the boundary representation from time integration. Boundary
quadrature 512/1024 gives consistent results. Without imposing an
electric-continuity constraint, the narrowest 0.0000125-degree weak
Faraday residual is about 1.2e-16 T/s, compared with roughly 1e-11 T/s
in the earlier representation. The actual electric fields remain
nonzero, about 5.8e-5 V/m. This is not the trivial zero-field solution.
See the :download:`steady boundary-quadrature study
<../validation/mage_boundary_lifting_boundary_refinement_2026-10-08.json>`.

The first dynamic study retains all eleven input samples and twenty-one
outputs, with the original held-input clock and each load's own initial
equilibrium. It compares lift-energy cutoffs 256/512/1024, not additional
evolving coordinates. The worst unconstrained 2-degree residuals are
5.65e-16, 3.64e-17 and 1.17e-18 T/s. These first diagnostics use the
same normal cutoff as the energy and therefore do not independently
qualify its tail. The analytic response electric jump decreases through
1.874/0.427/0.0535 nV/m. The magnetic-energy-norm increments are below
9.0e-8 and 1.3e-8. The optional matched-domain solves retain their
nonzero weak reactions; they are not used to claim an unconstrained
equation pass. See the :download:`dynamic lifting study
<../validation/mage_boundary_lifting_dynamic_2026-10-08.json>`.

An independent evaluation of the frozen degree-1024 history projects
the actual regional potential with quadrature 4096 and uses the
degree-5120 current boundary table. Normal cutoffs 2048/4096/5120 and
electric quadratures 64/128 are distinct controls. The worst 2-degree
residual is about 2.8e-20 T/s at the final evaluation, but narrow-band
dynamic discrepancies remain. A normal derivative jump contributes an
exact spherical Newton ring field; replacing its truncated series by
that known field preserves every retained harmonic. Independent direct
integration of :math:`1/(4\pi|\widehat r-\widehat r'|)` verifies the
ring evaluator's signs and normalization. This analytic evaluation
does not remove the whole narrow-scale discrepancy or qualify the
unchanged energy approximation.

The weak-test implementation also subtracts
:math:`A f(\phi)/\sin\theta` from the azimuthal field before integrating
its derivative-weighted part. This field has identically zero surface
curl within each test band, whose test vanishes at both edges. It
reduces roundoff cancellation without changing the physical fields.
Manufactured tests check the zero-curl background and retain a genuine
delta-function electric jump. This diagnostic repair alone does not
explain the physical improvement above.

Finer dynamic energy and independent interface checks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The next re-solves keep all 1102 evolving coordinates fixed and extend
only the harmonic evaluation of the lifted magnetic-energy form. This
includes every potential/current cross term. The same physical boundary
work, eleven prescribed input samples, twenty-one output times and
load-specific initial equilibria are retained. The degree-1024 replay
agrees with the first dynamic study to 5.8e-12 in relative magnetic-energy
norm. No extra exterior state, filtering, or resistive term is introduced.

.. list-table:: Maximum analytic electric jump during each re-solved history
   :header-rows: 1

   * - Lift-energy degree
     - Reference, nV/m
     - Response, nV/m
   * - 1024
     - 0.051959
     - 0.053491
   * - 2048
     - 0.024835
     - 0.024446
   * - 4096
     - 0.003171
     - 0.001918
   * - 5120
     - 0.003681
     - 0.002597

The successive reference/response history increments, measured in the
common degree-5120 magnetic-energy norm, are 1.72e-9/1.17e-9,
2.48e-10/1.58e-10 and 2.19e-11/1.38e-11. This is strong convergence
of this bulk observable under this one control. The last jump increment
is nevertheless nonmonotone: a small energy-norm error does not control
the interface trace. The optional matched-domain histories still have
weak reactions of about 8.4e-9/5.0e-9 of their boundary-work/forcing
scale. Imposing zero jump is not a substitute for checking the equations
in the removed test directions.

The :download:`finer-energy re-solves
<../validation/mage_boundary_lifting_energy_refinement_2026-10-08.json>`
save both total solutions and the two matched-domain comparisons.
These are aligned-dipole, zero-wind, fixed-load experiments in the
real m=6 Fourier pair, not a complete MAGE or IGRF validation.

Independent diagnostics freeze the new degree-5120 history. They include
all thirty rate samples: twenty-one saved outputs and the nine additional
left limits at interior input knots. Magnetic states remain continuous;
their rates are taken from the exact held-input evolution, not finite
differences. The normal magnetic rate is reconstructed from those rates,
while the electric curl is evaluated from the sheet law against
independent spatial tests. Using the ODE rate does not make this test
tautological: its spatial tests are not the finite evolution equations.

Normal degrees 2048/4096/5120 and electric quadratures 128/256 are varied
separately. The manufactured SH projection error is 1.7e-12. The
:download:`finite-SH normal evaluation
<../validation/mage_boundary_lifting_final_faraday_2026-10-08.json>`
completes, but its narrow-band residuals and normal-tail increments remain
material. Its very small broad-band residual must not be interpreted as
resolution of the singular normal trace.

The exact-ring evaluation exposes a diagnostic limitation as well:
at the smallest width, the square-root-distance quadrature rounds one
point exactly onto the logarithmic ring. That
:download:`interrupted diagnostic
<../validation/mage_boundary_lifting_final_line_faraday_2026-10-08.json>`
remains marked incomplete. The evaluator now explicitly rejects such
a point; it neither shifts the physical interface nor assigns a finite
value to the singular field. Ordinary Gaussian quadrature in cosine
latitude avoids that rounded node and completes the same thirty-sample
study. Its :download:`completed independent-coordinate report
<../validation/mage_boundary_lifting_final_line_cosine_faraday_2026-10-08.json>`
has the following degree-5120, order-256 results:

.. list-table:: Maximum weak-Faraday residual, T/s, with the exact normal ring
   :header-rows: 1

   * - Band half-width, degrees
     - Reference
     - Response
   * - 2
     - 1.11e-17
     - 6.39e-18
   * - 0.1
     - 4.93e-17
     - 2.95e-17
   * - 0.005
     - 1.21e-13
     - 7.47e-14
   * - 0.00025
     - 1.88e-13
     - 1.15e-13
   * - 0.0000125
     - 4.16e-13
     - 3.72e-13

These absolute numbers are diagnostics, not newly declared acceptance
thresholds. Ordinary Gaussian quadrature converges slowly for the
logarithm: the 2-degree reference result changes from 4.21e-17 at
order 128 to 1.11e-17 at 256. At 0.005 degrees the normal-degree
2048/4096/5120 results are 2.34e-13/1.43e-13/1.21e-13. Neither
control is silently regarded as exact. The matched-domain residuals
are larger in the narrowest bands, reaching about 9.7e-12/5.8e-12 T/s;
forcing the electric jump to zero has not fixed local Faraday consistency.

**Conclusion:** lifting fixes a demonstrated steady representation defect
and substantially improves dynamic trace convergence without increasing
the evolving state. It does not establish full interface convergence,
general curved-gap reconstruction, or the physical validity of neglecting
gap propagation. The next unresolved mathematical/numerical question is
whether the remaining regional normal-trace singularities and the
independent dynamic potential space converge together. Simply increasing
global harmonic cutoffs, or imposing the jump condition and dropping its
weak reaction, is not sufficient evidence. Production curved Simulation
remains disabled; earlier history-specific passes are not transferred.

Reproduction and regression checks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :download:`source archive
<../validation/mage_boundary_lifting_sources_2026-10-08.tar.gz>`
retains the finer-energy driver originally run from ``/private/tmp`` and
the final diagnostic sources and tests. It is a snapshot of this study,
not an archive of every earlier driver revision or the complete dirty
PynaMIT/Kompe worktrees. Each report identifies and hashes its input
checkpoints. The final report's historical ``meaning`` text describes
the default right-limit-only mode; its explicit thirty-entry ``samples``
list records the actual run with ``--both-rate-limits``. That docstring
has since been clarified without changing numerical code.

The final analytic-ring check can be repeated from the repository root
using the saved inputs and a fresh output path::

   python -m scripts.tools.check_lifted_faraday \
     docs/validation/mage_boundary_lifting_energy_refinement_2026-10-08.npz \
     --lift-degree 5120 --normal-degrees 2048 4096 5120 \
     --projection-order 4096 --electric-orders 128 256 \
     --analytic-lines --both-rate-limits --quadrature-coordinate cosine \
     --output /tmp/mage-lifting-ring-check.json

The focused NumPy run covers current boundary potentials, footprint
identities, held-input history rates, endpoint acceptance and current
sectors: 88 tests pass. The portable current-boundary tests also pass
with JAX: 30 tests. These are regression and identity checks, not a
full-repository test run or a replacement for the failed validation
gates above.

.. _gap-newton-faraday-audit:

Direct Newton and circulation checks of the lifted history
----------------------------------------------------------

The preceding narrow-band tests still approximated the regional
potential's normal magnetic rate by a finite harmonic series. Adding
its exact footprint line field removes the leading logarithm, but not
the remaining nonsmooth bulk-source tail. The next experiment holds
the saved solution, physical fields, input, current table and clock
fixed and removes that harmonic approximation of the regional term.

For the actual regional potential rate, evaluate

.. math::

   \dot q_{\rm regional}=S(-\Delta_\Omega\dot{\widetilde u}),
   \qquad
   {\dot A_{\rm regional}\over a}
     =-S(\widehat r\times\nabla_\Omega\dot{\widetilde u}),
   \qquad
   \operatorname{curl}_S\dot A_{\rm regional}
     =\dot q_{\rm regional}.

Here S is the spherical Newton single layer. The first evaluation
integrates the distributional Laplacian, including both footprint line
sources. The second uses first derivatives and obtains the normal flux
by integration by parts against the test gradient. Its vector potential
is a reconstructed diagnostic, not an additional evolving degree of
freedom. Neither construction uses the electric boundary equation to
obtain the magnetic rate. Both use analytic longitude integration and
adaptive latitude integration with logarithmic singularity subtraction;
no field-line displacement, fitted correction or finite-difference
derivative enters.

The current-generated normal rate still uses independently varied
harmonic cutoffs 4096/5120. The rapidly decaying finite-gap image and
upper-potential contributions retain cutoff 1024. Thus removing the
regional cutoff does not make the whole reconstruction exact.

The distinction matters at these scales. A regional trace can contain
a local kink and a term proportional to :math:`x_+^{3/2}`. Its
distributional Laplacian then contains both a line source and an
integrable :math:`x_+^{-1/2}` bulk source. Removing only the line's
logarithmic field leaves a nonsmooth normal-field tail. A global
degree-5120 evaluator has the rough angular scale 1/5120 radians,
about 1.3 km on this sphere; it should not be presumed to resolve
every regional field tested on a 567 m or narrower support. The
Newton evaluation uses the actual regional functions without adding
evolving coordinates or changing their energy/work equations. It is
a validation calculation, not a new operation inside every ODE step.

Controlled same-snapshot comparison
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The selected snapshot is the interior output at 64895.00961059722 s,
history index 19 and two-sided sample index 28. It was selected before
the new evaluation because it had the largest reference residual in
the preceding narrow-band report, not because it gave a favorable new
result. The following comparisons retain both total loads and both
footprints. They use identical square-root-distance quadrature of
order 32 and the same degree-5120 current normal field:

.. list-table:: Maximum reference weak-Faraday residual, T/s
   :header-rows: 1

   * - Half-width, degrees
     - Harmonics plus exact line
     - Direct Newton normal
     - Newton circulation
   * - 0.005
     - 1.20544e-13
     - 4.98713e-17
     - 5.07018e-17
   * - 0.00025
     - 1.87859e-13
     - 5.22737e-15
     - 5.22820e-15

Only the magnetic normal evaluation changes between columns. The
larger discrepancy was therefore predominantly diagnostic truncation,
not a need to alter the physical evolution. Circulation quadrature
16/32 differs by about 1.6e-22 T/s at 0.005 degrees and 3.0e-20 T/s
at 0.00025 degrees for the quoted maximum reference residual. These
small quadrature increments do not bound current-field truncation:
changing its cutoff 4096 to 5120 changes individual weak measurements
by roughly 2.2e-16 T/s in this snapshot.

The controlled :download:`harmonic evaluation
<../validation/mage_boundary_lifting_harmonic_control_2026-10-08.json>`,
:download:`direct normal integration
<../validation/mage_boundary_lifting_newton_probe_2026-10-08.json>` and
:download:`independent circulation
<../validation/mage_boundary_lifting_circulation_probe_2026-10-08.json>`
retain signed normal and electric contributions, not only maxima.

Refinement of the solution, not its diagnostic
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The same direct normal evaluator is also applied to the existing
energy-degree 2048/4096/5120 re-solves, keeping the evolving space fixed.
At the selected snapshot, with diagnostic cutoff 5120 and quadrature 32:

.. list-table:: Maximum reference residual under lift-energy refinement, T/s
   :header-rows: 1

   * - Energy degree
     - 0.005-degree band
     - 0.00025-degree band
   * - 2048
     - 1.28450e-15
     - 2.03440e-14
   * - 4096
     - 1.54067e-16
     - 4.79134e-15
   * - 5120
     - 4.98713e-17
     - 5.22737e-15

This supports actual improvement of the dynamic solution on the wider
band. It does not demonstrate a zero limiting narrow-band residual:
the last increment is nonmonotone, and independent field truncation
must still be budgeted. The source reports for
:download:`degree 2048
<../validation/mage_boundary_lifting_newton_L2048_2026-10-08.json>` and
:download:`degree 4096
<../validation/mage_boundary_lifting_newton_L4096_2026-10-08.json>`
also retain both load-specific matched-domain comparisons.

The narrower :download:`0.0000125-degree circulation check
<../validation/mage_boundary_lifting_circulation_narrow_2026-10-08.json>`
is an important negative result. It gives reference/response residuals
4.57e-13/3.98e-13 T/s at the selected snapshot, with quadrature 16/32
agreement. This band has physical half-width about 1.4 m; the other
bands correspond to about 28 m and 567 m on the inner sphere. These
are diagnostic support widths, not simulation cell sizes. No scale
or acceptance threshold is changed to discard the result. Removing
the normal-field evaluation error does not make the finite-space
solution satisfy Faraday at arbitrarily small scales, nor prove the
electric jump disappears under state refinement.

Full saved history at the narrow scales
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :download:`full circulation history check
<../validation/mage_boundary_lifting_circulation_history_2026-10-08.json>`
retains all thirty rate samples and both total solutions, rather than
only the selected snapshot. With current-normal cutoff 5120 and
quadrature 32, the maximum reference/response residuals are
5.43e-17/5.22e-17 T/s at 0.005 degrees and 5.70e-15/5.14e-15 T/s
at 0.00025 degrees. Electric-quadrature 16/32 refinement changes these
maxima very little. However, current-field cutoff refinement remains
a distinct uncertainty and the 4096/5120 difference must not be
discarded merely because the finest residual is small. Across the full
set of signed measurements it reaches 5.94e-16 T/s at 0.005 degrees
and 5.99e-16 T/s at 0.00025 degrees. The corresponding electric
quadrature increments are below 8e-22 and 3.2e-20 T/s. In particular,
the 5e-17 residual is not a demonstrated 5e-17 error bound.

Full-history :download:`degree-2048
<../validation/mage_boundary_lifting_circulation_history_L2048_2026-10-08.json>`
and :download:`degree-4096
<../validation/mage_boundary_lifting_circulation_history_L4096_2026-10-08.json>`
comparisons use the same circulation evaluator, all thirty samples,
current-normal cutoff 5120 and quadrature 16:

.. list-table:: Maximum residual over the full history, T/s
   :header-rows: 1

   * - Energy degree
     - 0.005 degrees, reference/response
     - 0.00025 degrees, reference/response
   * - 2048
     - 3.707e-15 / 3.719e-15
     - 2.034e-14 / 2.209e-14
   * - 4096
     - 5.596e-16 / 5.609e-16
     - 6.037e-15 / 5.126e-15
   * - 5120
     - 5.425e-17 / 5.223e-17
     - 5.704e-15 / 5.139e-15

The wider-band improvement is not confined to the selected snapshot.
The narrow response's last change is nonmonotone and smaller than
the independent current-field increment; it cannot establish a zero
limiting residual. The energy re-solves change the numerical solution,
whereas the cutoff and quadrature increments above evaluate a fixed
history. Those two kinds of uncertainty remain separate.

The matched-domain comparison is not a cure for the narrower-scale
error: its maximum reference/response residuals at 0.00025 degrees
are 2.63e-14/1.61e-14 T/s. The reduction from earlier, much larger
numbers is largely a corrected diagnostic, not additional evidence
that imposing the jump constraint solves all interface equations.
None of these checks supplies missing volume or endpoint passes for
the lifted history, and no acceptance threshold has been changed.

.. _gap-lifted-flux-budget:

Fixed-scale lower-boundary flux budget
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The completed :download:`flux budget
<../validation/mage_boundary_lifting_flux_budget_2026-10-08.json>`
applies the original pilot's unchanged scales and limits to this
**same lift-degree-5120 history**. It retains both footprints, both
m=6 phases, all thirty rate samples, both total solutions and their
difference. The original pilot's native input, radii, background field,
sheet loads, initialization and clock are checked; the retained m=6
input coefficients agree exactly. The load is longitude-independent,
so this is a decoupled Fourier sector, not a claim about the other
native input sectors.

Three current-field cutoffs, 2048/4096/5120, and three independent
spatial quadratures, 64/128/256, evaluate the frozen history. For each
control, uncertainty retains the larger of its two successive
increments of each physical side, then adds those side-wise estimates.
The adaptive Newton estimate is also included, conservatively converted
from the angular vector-potential channel norm to a weak-rate error.
For half-width w in radians and northern footprint colatitude theta_h,
the conversion uses

.. math::

   {\|\nabla_\Omega\psi\|_1\over\|\psi\|_1}
   \le {35/(16w)+6\over\sin(\theta_h-w)},\qquad
   \psi=(1-x^2)^3 f_6(\varphi),\quad |x|<1.

The correction receives the sum of the two total-field error estimates.
These are diagnostic refinement and adaptive-integration estimates,
not rigorous bounds on the omitted infinite current-field tail or
the error of the evolved solution.

.. list-table:: Maximum error estimates as percentages of the frozen pilot scales
   :header-rows: 1

   * - Half-width
     - Residual plus uncertainty
     - Uncertainty alone
     - Measurements passing
   * - 2 degrees
     - 0.000103572%
     - 0.000102989%
     - 360/360
   * - 5 degrees
     - 0.000931488%
     - 0.000931430%
     - 360/360
   * - Unchanged limit
     - 0.1%
     - 0.01%
     - All required

All 720 measurements pass this scoped test, and reversing the Faraday
sign fails the negative control at both widths. The 5-degree residual
is nonmonotone on coarser quadratures; the budget includes those
increments rather than selecting the smallest residual. At order 256,
the maximum reference/response residuals are 5.37e-22/5.40e-22 T/s
at 2 degrees and 5.56e-23/5.72e-23 T/s at 5 degrees. Those very small
raw numbers are **not** the numerical error claim: the uncertainty
in the table is much larger and is retained.

At all nine interior input knots the lower electric curl agrees
exactly between the two rate limits. The largest normal-rate difference
is 5.43e-22 T/s. This is consistent with continuous state/current and
fixed lower conductance and wind in this particular pilot, even though
the upper incoming drive changes. No temporal differencing or averaging
across a knot is used.

The independent reports for :download:`orders 32/64
<../validation/mage_boundary_lifting_circulation_resolved_2026-10-08.json>`,
:download:`order 128
<../validation/mage_boundary_lifting_circulation_resolved128_2026-10-08.json>`
and :download:`order 256
<../validation/mage_boundary_lifting_circulation_resolved256_2026-10-08.json>`
retain the signed physical contributions. The first two use the
active-channel source snapshot below; the final run uses the
latitude-reuse snapshot. Each report's three diagnostic source hashes
were verified against its archive. The :download:`budget and final
evaluator sources
<../validation/mage_boundary_lifting_flux_budget_sources_2026-10-08.tar.gz>`
preserve the executed budget script as well. These are snapshots of
the study's selected sources, not of both complete dirty repositories.

This passes the declared finite-width lower-boundary check for the
lifted history, **not all of G3 or the model**. Current source/Green
quadrature, state and energy assembly convergence, the small-scale
electric jump, other Fourier sectors, and the common-history volume
and endpoint reconstruction remain distinct controls. Earlier
histories' passing gates are not transferred to this one. The physical
slow-evolution regime also remains unquantified.

Independent identities and evaluation cost
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A new manufactured test checks Newton normal flux against vector-potential
circulation through both footprints, including the distributional kink.
It exercises integrated and sine-graded regional coordinates and batched
rates; neither side uses an evolved solution or an electric constitutive
law. Both cases pass. Earlier smooth-harmonic, footprint-line and
independent-Jacobi-source tests continue to pass.

Newton setup now omits Fourier channels whose input coefficients are
**identically zero**. There is no small-amplitude threshold or change of
basis. The :download:`archived-evaluator comparison
<../validation/mage_newton_sector_cost_2026-10-08.json>` uses 42 native
rate fields at four probes. Both normal and vector-potential values
are bit-for-bit identical in that comparison. Observed times change
from 4.96 to 2.17 s for the normal and 3.81 to 2.01 s for the vector
potential. These are small diagnostic timings on the current machine,
not a simulation-wide performance claim.

The :download:`direct-normal source snapshot
<../validation/mage_boundary_lifting_newton_sources_2026-10-08.tar.gz>`
and :download:`circulation source snapshot
<../validation/mage_boundary_lifting_circulation_sources_2026-10-08.tar.gz>`
preserve the executed evaluators before that exact-zero optimization.
Their reports hash the same saved inputs and identify the selected
time samples. This round changes diagnostics and evaluation cost, not
the model equations or production Simulation support.

The :download:`active-channel evaluator and benchmark sources
<../validation/mage_boundary_lifting_active_sources_2026-10-08.tar.gz>`
preserve the subsequent exact-zero optimization and its timing driver.
Focused checks pass: all 69 NumPy tests for footprint/history/current-boundary
contracts, including both new cross-footprint Stokes tests, ten NumPy Newton and
field-reconstruction checks, and four JAX Newton/coordinate checks.
All ten tests in the off-surface regional-potential-field module also
pass after the optimization. These are focused regression runs, not
the full repository suite.

The harmonic part of the diagnostic now evaluates its latitude
functions once per distinct latitude and reuses them across longitude.
The :download:`native replay
<../validation/mage_boundary_lifting_latitude_reuse_2026-10-08.json>`
reproduces all signed normal, curl and residual arrays exactly in the
selected case. Its :download:`executed sources
<../validation/mage_boundary_lifting_latitude_sources_2026-10-08.tar.gz>`
are preserved. The first optimization attempt shadowed the quadrature
variable with a Fourier order, producing correct arrays but incorrect
quadrature labels. That :download:`mislabelled report
<../validation/mage_boundary_lifting_latitude_metadata_error_2026-10-08.json>`
is preserved and excluded from all comparisons; the corrected run uses
separate names and verifies labels as well as field values.

.. _gap-lifted-upper-cusp:

Upper trace after boundary-potential lifting
---------------------------------------------

The next audit checks **the same lifted native m=6 history**, not a
different earlier trajectory whose endpoint tests happened to pass.
It retains both total loads and all thirty rate samples, including
both limits at input knots. The lower normal field uses the regional
Newton integral. The upper normal field includes the current-potential
lift and the independent potential's actual high-degree continuation.
Each boundary's electric field comes from its own constitutive law,
including the prescribed incoming drive. The two sides of Faraday are
computed separately: magnetic rates come from the ODE, not from
differentiating E or differencing successive magnetic outputs.

This reveals a substantial upper-boundary error that the lower flux
tests did not detect. Its maximum over the fixed endpoints and clock is
2.13e-13 T/s for the reference and 2.17e-13 for the response. It is
already present at each load's own equilibrium, so it is not explained
by an initial magnetic jump or an input-knot derivative convention.
Extending only the normal-field evaluator does not remove it.

Independent SH tests of upper normal Faraday distinguish a trial-space
error from an inaccurate curl stencil. They integrate the actual
impedance electric field against rotated SH gradients and compare with
the magnetic rate's SH coefficients. Test degrees within the evolved
upper space have residuals near 1e-22 T/s. Omitted odd degrees 193, 257
and 385 retain residuals near 1e-12 T/s. Latitude quadratures 256/512/1024,
split at the equator, reproduce those defects. A small residual in
retained Galerkin equations therefore does not validate the untested
field; these independent higher-degree tests are essential.

The :download:`ordinary-harmonic re-solves
<../validation/mage_lifted_upper_space_2026-10-08.json>` keep the original
coordinates and equatorial tails and add all m=6 harmonics up to the
named degree. They retain the magnetic-energy and boundary-work cross
terms and reinitialize each load in its own equilibrium. They do not
change the incoming field, physical loads or clock.

.. list-table:: Maximum endpoint normal-Faraday residuals
   :header-rows: 1

   * - Upper representation
     - Evolving coordinates
     - Reference (T/s)
     - Response (T/s)
   * - Original degree 192 plus cubic tails
     - 1102
     - 2.13146e-13
     - 2.16762e-13
   * - Add smooth harmonics through 256
     - 1230
     - 2.44439e-13
     - 2.48660e-13
   * - Add smooth harmonics through 384
     - 1486
     - 1.20421e-13
     - 1.22515e-13
   * - Degree 192 plus two quadratic cusp coordinates
     - 1104
     - 2.32542e-16
     - 2.31712e-16

The full :download:`original
<../validation/mage_lifted_endpoints_baseline_2026-10-08.json>`,
:download:`degree-256
<../validation/mage_lifted_endpoints_U256_2026-10-08.json>` and
:download:`degree-384
<../validation/mage_lifted_endpoints_U384_2026-10-08.json>` diagnostics
retain the signed physical sides and higher-degree tests. Adding more
smooth harmonics moves the first omitted moment rather than efficiently
resolving the trace. The :download:`harmonic-study sources
<../validation/mage_lifted_upper_harmonic_sources_2026-10-08.tar.gz>`
preserve that version of the re-solve and diagnostic.
The final-source baseline replay reproduces every saved pointwise
magnetic-rate, curl and residual array of the earlier baseline exactly.

Why two quadratic coordinates help
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For the grazing current, the upper curl-free magnetic potential p_M
contains a term proportional to

.. math::

   \sin^m\theta\,\mu|\mu|\,h_m(\varphi),\qquad
   \mu=\cos\theta.

Its physical amplitude includes the current's longitude derivative;
that phase rotation belongs to the current-to-potential map. The lifted
coordinate is :math:`\widetilde v=v-p_Mj`, and the physical upper trace
is :math:`T-\nabla_\Omega\widetilde v`. A space containing only smooth
harmonics and cubic equatorial tails cannot efficiently represent this
quadratic contribution introduced by the lift. The continuum variable
change is exact; keeping an unsuitable finite space after that change
is not exact.

The new experiment adds the **canonical cosine and sine** phases of
this shape, subtracting their SH projection through degree 192 to avoid
duplicating existing coordinates. Their amplitudes are independent
evolved magnetic states. They are not fitted to a residual, tied to
current coefficients, or prescribed corrections to a saved solution.
The original cubic tails remain. All new magnetic-energy and work cross
terms are assembled, with no added smoothing, damping, interface width,
regularization or boundary parameter.

An initial prototype mistakenly reused the current-potential phase
rotation for these canonical potential coordinates. Its sine column
had the wrong sign for the longitude-pairing assembly. The files named
``mage_lifted_upper_cusp*`` and ``mage_lifted_endpoints_cusp*`` are
**excluded**, not evidence for or against energy-cutoff convergence.
Their :download:`source snapshot
<../validation/mage_lifted_cusp_phase_error_sources_2026-10-08.tar.gz>`
is retained. The corrected helper differentiates the two canonical
profiles directly. An independent test checks their SH moments and
arbitrary-longitude reconstruction, in both NumPy and JAX. New
checkpoints explicitly identify the phase convention; readers reject
the old ambiguous prototype.

Controlled energy and field checks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The corrected :download:`energy-degree-2048
<../validation/mage_lifted_quadratic_E2048_2026-10-08.json>`,
:download:`4096
<../validation/mage_lifted_quadratic_E4096_2026-10-08.json>` and
:download:`5120
<../validation/mage_lifted_quadratic_E5120_2026-10-08.json>` re-solves
change only the new quadratic coordinates' energy terms and cross
terms. The original lifted metric stays fixed. Every metric passes
Cholesky factorization without a diagonal shift or a removed mode.
These are high-degree **setup evaluations**, not thousands of new
evolved coordinates, and do not qualify other energy approximations.

The corresponding independent :download:`2048 endpoint report
<../validation/mage_lifted_endpoints_quadratic_E2048_2026-10-08.json>`,
:download:`4096 report
<../validation/mage_lifted_endpoints_quadratic_E4096_2026-10-08.json>` and
:download:`5120 report
<../validation/mage_lifted_endpoints_quadratic_E5120_2026-10-08.json>`
use the same field cutoffs 2048/4096/5120 and derivative steps
1e-4/5e-5/2.5e-5 radians. At their common final field evaluation, the
two successive energy-refinement increments of either physical side
are at most 8.82e-20 and 1.21e-20 T/s. The endpoint residual remains
about 2.33e-16 T/s. This is a stable improvement, not a demonstrated
zero residual. The independent upper moments beyond degree 192 fall
below 2.00e-15 T/s at the named test degrees; changing their diagnostic
quadrature does not account for the improvement.

These checks isolate one consequential representation defect. They do
not qualify the omitted infinite field tails, all current-source
quadratures, joint state-space convergence, mapped electric field,
volume equations or the complete interface norm. The new trajectory
does not inherit those gates from an earlier saved history.

Same-trajectory lower flux check
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :download:`completed lower-boundary report
<../validation/mage_lifted_lower_quadratic_E5120_2026-10-08.json>`
re-evaluates the quadratic-enriched trajectory itself. It includes the
appended upper potential's continuation into the lower normal field,
as well as both current-potential lifts. The actual regional normal
flux is evaluated through its independent vector-potential circulation.
Neither side is obtained from the other boundary equation. The new
states are not merely inserted into an older acceptance report.

The :download:`scoped final summary
<../validation/mage_lifted_quadratic_summary_2026-10-08.json>` verifies
the original pilot's physical data, m=6 input coefficients and thirty
time/rate samples before reusing its unchanged scales. It retains
both footprints, both Fourier phases, both totals and their difference.
The two independent controls remain current-field degrees
2048/4096/5120 and spatial quadratures 64/128/256. Each contributes the
larger of its two successive side-wise increments; the adaptive Newton
estimate is included using the same test-gradient bound as
:ref:`gap-lifted-flux-budget`. The Newton relative tolerance here is
1e-8; its measured estimate is included rather than silently treated
as exact. No acceptance threshold is changed.

.. list-table:: Same enriched history, fixed pilot scales
   :header-rows: 1

   * - Half-width
     - Residual plus uncertainty
     - Uncertainty alone
     - Measurements passing
   * - 2 degrees
     - 0.000208100%
     - 0.000207503%
     - 360/360
   * - 5 degrees
     - 0.001038486%
     - 0.001038436%
     - 360/360
   * - Unchanged limit
     - 0.1%
     - 0.01%
     - All required

All 720 measurements pass and reversing the Faraday sign fails the
negative control at both widths. The raw finest residuals are about
5.7e-22 and 5.3e-23 T/s, respectively; these are not substituted for
the much larger uncertainty estimates above. The nonmonotone coarse
5-degree results are retained in those estimates.

This is a completed finite-width lower-boundary check on the same
trajectory as the improved upper endpoint tests, not complete G3.
Mapped-E and volume reconstruction, interface-jump convergence,
independent energy/work, joint source/state refinement, and the other
native Fourier sectors and loads remain unqualified for this candidate.
No additional result was assumed to transfer from the earlier histories.

Reproduction and focused regression checks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :download:`executed source snapshot
<../validation/mage_lifted_quadratic_sources_2026-10-08.tar.gz>` contains
the new drivers, shared trace/history readers, relevant numerical
helpers, regression tests and summary script. The six corrected
energy/endpoint reports' 54 recorded input/source references were
checked against their files and all matched. The archive is a selected
study snapshot, not both complete dirty repositories; saved current
tables and histories are separately identified by path and hash.

The 84-test NumPy run covers regional traces, current boundary potentials
and native history contracts. Eight additional focused NumPy/JAX tests
cover coordinate selection and independent canonical-phase identities
at orders 1, 2 and 6. Ruff and the strict Sphinx build pass. None of
these focused checks claims a full repository run or full-model acceptance.
Another 142 NumPy benchmarks pass for field-line induction, radial
Alfvén induction, passive impedance and interhemispheric coupling.
The additional symbolic suite initially could not be collected because
SymPy was absent. The follow-up below installs it and records the actual
run; the earlier failed collection is not counted as a pass.

From the repository root, with the recorded input checkpoints present,
the corrected re-solve and endpoint diagnostic can be repeated to fresh
output paths::

   python -m scripts.tools.check_lifted_upper_space \
     --degrees 192 --quadratic-cusp --cusp-energy-degree 5120 \
     --output /tmp/quadratic-replay.json
   python -m scripts.tools.check_lifted_endpoints \
     docs/validation/mage_boundary_lifting_energy_refinement_2026-10-08.npz \
     --upper-extension /tmp/quadratic-replay.npz --upper-degree 192 \
     --upper-test-degrees 6 20 64 128 192 193 256 257 384 385 512 \
     --upper-quadratures 256 512 1024 \
     --output /tmp/quadratic-endpoints.json

Both commands reject an existing output instead of overwriting evidence.
Refining ``--cusp-energy-degree`` changes only the appended coordinates'
energy assembly, not the original metric. Do not relabel that experiment
as convergence of the entire magnetic energy.

The independent lower check of that same fresh checkpoint is::

   python -m scripts.tools.check_lifted_faraday \
     docs/validation/mage_boundary_lifting_energy_refinement_2026-10-08.npz \
     --lift-degree 5120 --upper-extension /tmp/quadratic-replay.npz \
     --both-rate-limits --regional-newton circulation \
     --newton-tolerance 1e-8 --electric-orders 64 128 256 \
     --band-half-widths 2 5 --output /tmp/quadratic-lower.json

.. _gap-lifted-common-reconstruction:

Common lifted reconstruction and symbolic verification (2026-10-08)
-------------------------------------------------------------------------------

The next diagnostic uses the **same** quadratic-enriched trajectory,
not the older untransformed current/potential history. Both total loads
and all thirty held-input rate samples are retained. The potential
field consists of the direct regional free-sheet field, its smooth
finite-gap image, the independent upper potential, and **both**
current-potential lifts. The zero-normal current field is added to
this potential field. The electric boundary laws still use their
exact lifted traces, including the independently evolved quadratic
upper coordinates. No Faraday defect is subtracted from either field.

For a single degree n, the free potential above the sheet and the
regular image are, with magnetic trace coefficients in tesla,

.. math::

   V_{\rm free}(r)=a\frac{n}{2n+1}\tilde u_n
                    \left(\frac a r\right)^{n+1},\qquad
   V_{\rm image}(r)=R\left[\tilde v_n-
         \frac n{2n+1}\left(\frac a R\right)^{n+2}\tilde u_n\right]
         \left(\frac rR\right)^n.

The field is minus the physical gradient. The two lifts are continued
through the same two-boundary harmonic problem; they must not be omitted
because they cancelled from the *local boundary-current expressions*.
An independent manufactured test compares this decomposition with the
complete boundary-normal solution at both spheres and in the volume,
including mixed-amplitude batches and an exact zero field. It passes
with NumPy and JAX. The matching symbolic test derives the free/image
split from the solid-harmonic boundary equations, not from the evaluator.

SymPy 1.14.0 was installed in the existing test environment. All thirty
symbolic tests pass, including the driven ideal normal electric field,
shell Green function, force-free and Faraday identities, interface
counterexamples and boundary work. The focused numerical run has 264
passing tests across NumPy/JAX for regional fields, field-line induction,
ribbon diagnostics and gap-field reconstruction. These are independent
benchmarks, not a theorem for arbitrary singular solutions.

The analytic lower-footprint E_phi jump is now evaluated on this same
enriched history. Its maximum over the fixed longitude samples, times
and two footprints is 3.7462e-12 V/m for the reference and 2.6322e-12 V/m
for the response. Refining the appended energy terms through
2048/4096/5120 changes the signed jumps by at most 1.01e-15 and
7.71e-16 V/m. Thus this small but nonzero spatial jump is not removed
by that particular integration refinement. It remains distinct from
a permissible temporal E step and is not evidence of a finite-width
current sheet or full interface convergence.

The original endpoint diagnostics are preserved: the electric curl
arrays are bitwise unchanged. Relaxing only the direct Newton tolerance
from 1e-9 to 1e-8 changes the normal-rate arrays by at most 2.35e-22 T/s,
well below the measured 2.33e-16 T/s endpoint residual. The largest
residual occurs at a later input-knot right limit, not at initialization.

Reproduce the common reconstruction to a fresh output path with::

   python -m scripts.tools.check_lifted_endpoints \
     docs/validation/mage_boundary_lifting_energy_refinement_2026-10-08.npz \
     --upper-extension docs/validation/mage_lifted_quadratic_E5120_2026-10-08.npz \
     --upper-degree 192 --normal-degrees 5120 --derivative-steps 5e-5 \
     --newton-tolerance 1e-8 --interface --mapped-electric \
     --ribbon-order 8 --theta-intervals 16 \
     --output /tmp/lifted-common.json

The initial independent ribbon-quadrature runs use orders 8, 12 and 16
on this unchanged history. ``--volume`` additionally differentiates the
reconstructed E at the four original volume probes and compares the
magnetic curl with the independently mapped volume-current rate.
That implementation is **not** a reported volume pass. Every output
retains ``full_model_accepted=false`` and remains ``completed=false``
until all its requested checks finish. Current-layer quadratures,
the magnetic trace cutoff and the field-differencing step require their
own refinements; varying ribbon order alone cannot qualify them.

The :download:`selected executed sources
<../validation/mage_lifted_common_sources_2026-10-08.tar.gz>` preserve
the common reconstruction, equation tests and numerical dependencies
listed above. Completed interface diagnostics for appended-energy
cutoffs :download:`2048
<../validation/mage_lifted_interface_E2048_2026-10-08.json>` and
:download:`4096
<../validation/mage_lifted_interface_E4096_2026-10-08.json>` retain the
signed arrays and provenance. As before, this is a selected study
snapshot, not an archive of both complete repositories.

Same-history equilibrium and magnetic-volume checks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :download:`endpoint electric fields
<../validation/mage_lifted_boundary_E_2026-10-08.json>` are evaluated
from their own sheet/upper laws. Geometric transport of the initial
field agrees with the other endpoint within 8.57e-12 V/m on the six
upper-terminating lines and 9.86e-18 V/m on the three conjugate lines.
The saved initial coordinate rates are small but **not set to zero**:
their maxima are 4.59e-21 and 1.35e-21 T/s for the two totals. These
figures are therefore an equilibrium compatibility diagnostic, not a
substitute for integrating the actual saved magnetic rate.
Later, the required inductive E change reaches 4.67e-4 V/m, comparable
to the endpoint E itself. The dynamic ribbon test cannot pass simply
because induction is a negligible correction.

The :download:`first magnetic-volume run
<../validation/mage_lifted_volume_magnetic_F32_2026-10-08.json>` is
complete. It independently differentiates the full lifted magnetic
rate at the original four probes and compares its curl with mu0 times
the independently evaluated field-aligned current rate. Both volume
and terminating-mode currents are included. Separating delta sheets
do not intersect these particular probes. All thirty rate samples
and both totals are retained.

.. list-table:: Maximum sampled magnetic equation defects
   :header-rows: 1
   :widths: 25 35 40

   * - Differentiation step
     - Ampere relative defect
     - Radially scaled divergence defect
   * - 4e-4
     - 2.43e-8
     - 1.37e-9
   * - 2e-4
     - 8.22e-9
     - 1.18e-9
   * - 1e-4
     - 8.37e-9
     - 2.26e-9

Here each Ampere defect uses that total's peak-in-time vector current
signal at the same probe; divergence uses the corresponding magnetic
rate signal, with radius restoring the units. These are explanatory
ratios, **not newly chosen acceptance scales**. Signed dimensional
terms are retained in the report. The smaller steps reach a numerical
floor, rather than showing uninterrupted fourth-order convergence.
Flux integration uses order 32, sheet and nearest-image orders 160/64,
and remote-image degree 64. Separate flux-order 48/64 runs are needed
to distinguish field integration from differentiation error. No
volume E curl, energy/work or distributional-interface pass is inferred
from these magnetic tests. The completed refinement below extends this
first run.

For this focused check use ``--volume magnetic``; bare ``--volume``
still requests the much slower independent mapped-E Faraday check.
The :download:`executed volume/boundary sources
<../validation/mage_lifted_volume_sources_2026-10-08.tar.gz>` include
the original magnetic-run driver at archive root, the separately
hash-verified ``boundary_electric_driver.py``, and the later driver
under ``scripts/tools``. The latter retains endpoint E separately from
the upper-moment quadrature's local E, so those optional diagnostics
can be combined without overwriting the endpoint arrays. No physical
formula changed between those driver versions.

The full volume diagnostic now accepts a separately evaluated normal
trace at its seed sphere. This avoids using the volume current-layer
quadrature as a boundary evaluator: that current field has exactly zero
normal trace by construction, but its on-sphere integral is not a stable
way to recover the trace. The potential part, including both lifts,
still supplies its actual nonzero normal field. This changes only the
reported seed defect and its transported prediction, not the reconstructed
E, its independently differentiated curl, or the measured volume Faraday
residual. Volume-to-boundary convergence is still a separate requirement.

A negative-control test deliberately supplies a false normal trace that
cancels the seed diagnostic of an incompatible sheet field. The actual
volume Faraday error remains unchanged and detectable. This and the
existing manufactured propagation checks pass in all ten NumPy/JAX
cases. A zero reported seed defect therefore cannot manufacture a
volume-equation pass.

Completed magnetic refinement and first native ribbon result (2026-10-09)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The flux-order 32/48/64 magnetic runs are now complete, each at all three
derivative steps. Their :download:`signed-source comparison and summary
<../validation/mage_lifted_magnetic_volume_summary_2026-10-09.json>`
retains source hashes, dimensional errors and physical-side increments.
The independently calculated current sources are identical across these
refinements. Magnetic-field changes decrease from 1.6195e-9 to 1.4496e-11
of the fixed order-32 peak-in-time norm at each probe and total. At step
2e-4, the maximum Ampere defect is 8.22e-9, 2.24e-9 and 2.71e-9 for
the three flux orders. Divergence and the finest derivative steps show
a numerical floor: there is no claim of monotonic derivative convergence
below it. All nine combinations remain below 2.46e-8 in these explanatory
magnetic-equation ratios. Surface/image quadratures and the remote-image
cutoff have not been independently qualified by this experiment.

The :download:`first full dynamic ribbon check
<../validation/mage_lifted_mapped_Q8_F32_2026-10-08.json>` also completes.
It integrates the same full lifted magnetic rate at order eight per
angular interval, retaining both total loads and all thirty rate samples.
The largest component error in the other endpoint's electric law is
2.466e-11 V/m; the largest vector error is 2.834e-11 V/m. The latter
occurs during evolution, not only in the initial equilibrium. The maximum
vector mismatch relative to each line/total's peak physical E is
4.982e-7 on upper-terminating lines and 9.326e-6 on conjugate lines.
Those ratios describe this run; they do not reset the frozen pilot
acceptance scales. The dynamic induction reaches 4.568e-4 V/m in a
component, so agreement does not come from a negligible induction term.
No endpoint equation supplies the integrated magnetic rate.

Orders twelve and sixteen are still running on the unchanged history.
One ribbon rule alone cannot establish convergence. This ribbon run uses
remote-image degree 192, while the magnetic-volume runs use degree 64;
their image-cutoff comparison remains a separate control, not a hidden
equivalence assumption. A first full native volume Faraday run now uses
order-eight ribbons and image degree 64, with the separately supplied
normal seed trace described above. It is not yet a volume pass.

All 311 focused numerical/symbolic tests pass in the requested NumPy/JAX
run (symbolic tests have their own NumPy-only parametrization). The
:download:`updated seed-diagnostic sources
<../validation/mage_lifted_seed_diagnostic_sources_2026-10-09.tar.gz>`
preserve this driver, its helpers and the negative-control test. Earlier
source archives remain unchanged for the already running ribbon jobs.

.. _gap-lifted-independent-work:

Independent energy/work of the enriched history (2026-10-09)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :download:`physical field-integral audit
<../validation/mage_lifted_work_2026-10-09.json>` now completes for the
same 1104-coordinate, quadratic-enriched m=6 history. It evaluates

.. math::

   {dU_B\over dt}+P_P+P_H+P_Z+P_d=0,
   \qquad {dU_B\over dt}={1\over\mu_0}\int b\cdot\dot b\,dV,

including the potential lower region. Boundary terms are the sheet
Pedersen and Hall powers, the passive upper load and the prescribed
incoming drive. The saved ODE supplies the state and rate, but neither
the saved evolution metric nor its work matrix supplies these measured
integrals. No time difference, regularization, fitted cancellation or
modified boundary law is introduced. This tests energy assembly and
work signs; even an exact energy balance would not prove local Faraday.

The potential integral retains both current-potential lifts, their
cross terms with the regional field and independent upper field, and
the finite-gap image. The regional self-energy is evaluated directly.
The zero-normal current field is orthogonal to potential fields in
the gap; its energy retains every regular/paired/terminating cross
term. Both actual real m=6 phases are kept. Axisymmetric loads allow
exact longitude integration of their quadratic powers; no longitude
averaging is applied to the states themselves.

The maximum residual is 0.000500 W for the reference and 0.000508 W
for the response, against maximum net power rates of 17.83585 MW and
18.71163 MW. Hall work is below 9.30e-12 W. All thirty samples are
included, with both rate limits at internal input knots and both loads'
own initial equilibria. This is not a steady-only result or a pass
obtained by subtracting the two totals.

Independent controls keep that trajectory fixed:

.. list-table:: Energy/work fixed-history controls
   :header-rows: 1
   :widths: 42 28 30

   * - Control
     - Three levels
     - Largest estimated power error
   * - Boundary quadrature
     - 512 / 1024 / 2048
     - 7.66e-6 W
   * - Regional potential self-energy
     - 512 / 1024 / 2048
     - 0.06602 W
   * - Lift-energy harmonic degree
     - 2048 / 4096 / 5120
     - 9.96e-5 W
   * - Current angular quadrature
     - 128 / 192 / 256
     - 9.72e-6 W
   * - Current radial quadrature per panel
     - 4 / 8 / 12, with 32 panels
     - 0.000942 W
   * - Current-field harmonic degree
     - 128 / 256 / 512
     - 7.756 W

Each estimate is the larger of the last two absolute increments at
each sample and total. Boundary terms are estimated before summing,
so cancellation between load and drive does not suppress uncertainty.
The combined five-control uncertainty is at most 0.06614 W for the
reference and 0.03086 W for the response. Radial increments need not
be monotone at this tiny scale; no extrapolated exactness is claimed.

The separate :download:`current-field cutoff run
<../validation/mage_lifted_work_field_cutoffs_2026-10-09.json>` now
completes as well. Its common degree-512 evaluation reproduces the
first run's energy, rates and boundary powers bitwise. The successive
current-energy-rate increments are 7.659 / 0.8443 W for the reference
and 7.756 / 0.8529 W for the response. Including this sixth control
gives uncertainties of 7.661 W and 7.758 W, and 0.1035 W for their
correction. All **90** sample/total/correction checks meet the original
frozen power budgets. The residual plus estimated uncertainty is also
below 4.296e-7 of these smaller sector-specific physical power scales;
that explanatory ratio does not replace the frozen pilot scale.

The :download:`signed budget and source hashes
<../validation/mage_lifted_work_budget_2026-10-09.json>` preserve each
control, its two increments, dimensional uncertainty and qualifications.
Its :download:`reproduction script
<../validation/mage_lifted_work_budget_2026-10-09.py>` checks the common
history, sources, clock and final evaluation before combining errors.

The current integral uses a finite degree-512 SH poloidal field and
the solenoidal P512 radial Hermite table, with an analytic toroidal
field. This is **not** the untruncated source-layer ribbon evaluator.
The degree-128/256/512 control estimates its harmonic-tail uncertainty;
source/table errors, lower projection quadrature and agreement of
energy tails with the direct field are not qualified by these six
controls. Their precision does not establish a continuum energy norm
or local Faraday. No full-model or workflow gate is enabled here.

Fifteen energy-audit tests pass, including independent solid-harmonic
volume integrals with all lift cross terms, and manufactured current
fields checking both real phases and both sheet families. A paired-sheet
parity indexing error in the new audit helper was caught and fixed by
those tests before the native runs; it was not a change to the model
equations. The focused suite now passes all 326 tests, including the
portable NumPy/JAX paths and the NumPy-only symbolic/CPU audits.
The :download:`first audit sources
<../validation/mage_lifted_work_sources_2026-10-09.tar.gz>` and
:download:`cutoff-audit sources
<../validation/mage_lifted_work_cutoff_sources_2026-10-09.tar.gz>`
preserve the exact versions used by their respective runs.

The :download:`order-twelve native ribbon report
<../validation/mage_lifted_mapped_Q12_F32_2026-10-08.json>` subsequently
completes on this same history. Its largest E vector residual is
8.337e-11 V/m for the reference and 8.357e-11 V/m for the response.
The order-eight to order-twelve integral changes by at most
7.652e-11 / 7.664e-11 V/m. Required and geometrically transported
endpoint fields are bitwise identical between these runs; only the
ribbon rule changes. The worst residual is 1.630e-7 of the original
per-line frozen E scale, and the increment is below 2.281e-8 of that
scale. These errors are not monotonically decreasing; one increment
does not satisfy the three-level diagnostic contract. Order sixteen
and the independent volume curl-of-E calculation remain pending.

Completed ribbon rule and extended work controls (2026-10-09)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :download:`order-sixteen ribbon report
<../validation/mage_lifted_mapped_Q16_F32_2026-10-08.json>` completes
on the unchanged enriched trajectory. Its maximum vector residual is
2.822e-11 V/m for the reference and 2.826e-11 V/m for the response.
The :download:`three-level frozen-budget comparison
<../validation/mage_lifted_ribbon_budget_2026-10-09.json>` retains
the signed physical-side increments and their dimensional uncertainty.
All 810 line/sample/total-or-correction checks pass for the ribbon
quadrature control. The largest estimated uncertainty is 7.664e-11 V/m.
Residuals are not monotonic at this very small scale; no tail bound or
continuum exactness is inferred. The :download:`comparison script
<../validation/mage_lifted_ribbon_budget_2026-10-09.py>` verifies
the source hashes, unchanged endpoint laws, geometry and two-sided clock.
The old pilot supplies only the original frozen measurement scales.
Source, surface/image and harmonic-continuation errors still require
their own controls; the volume-Faraday run is separate.

The :download:`extended energy/work budget
<../validation/mage_lifted_work_extended_budget_2026-10-09.json>` now
adds three controls to the six already reported above:

* Lower-potential projection quadrature 4096/6144/8192. All potential
  energy controls are re-evaluated at the common order-8192 anchor.
  Projection increments are below 6.18e-8 W.
* Current radial field-table panels 128/256/512. The successive
  maximum rate increments are 0.01298 and 0.000943 W.
* Independent orders 4/8/12 for those radial difference integrals,
  with a power uncertainty below 2.79e-10 W.

The radial comparison reuses **geometry-only** integrals of changes
in the magnetic Gram matrix, including regular/sheet cross terms.
They are applied to the new history's current and current-rate
coordinates. No old trajectory or its acceptance result is substituted.
Potential and toroidal fields cancel exactly from this particular
radial-table difference. The new :download:`budget reproduction script
<../validation/mage_lifted_work_extended_budget_2026-10-09.py>` checks
the shared geometry, current ordering and source hashes explicitly.

The nine-control uncertainties are 7.6685 W, 7.7653 W and 0.1036 W
for the reference, response and correction. Maximum residuals are
0.000500, 0.000508 and 0.00000750 W. All 90 checks still pass the
unchanged frozen budgets. Source/Green quadratures, the direct-layer
energy tail and local field equations remain separate; this is not
a completed G4 or full-model gate. The :download:`projection-audit
sources <../validation/mage_lifted_work_projection_sources_2026-10-09.tar.gz>`
preserve the extended audit version without replacing earlier archives.

.. _gap-lifted-joint-refinement:

Joint lifted-state convergence and finite-area observables (2026-10-09)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The complete enriched energy-coordinate system is now saved alongside
the history. Exporting it leaves every previously saved state and rate
bitwise unchanged. Its physical convention is H=K K.T, z=K.T x,
z_dot=A_energy z+f_energy. A reduced trial space is assembled by the
full metric projection, using QR of K.T restricted to its active
coordinates. It is **not** a principal submatrix of the physical ODE
generator, and no singular-value cutoff or regularization is added.

The :download:`joint re-solves
<../validation/mage_lifted_joint_subspaces_2026-10-09.json>` retain
the same incoming history, both loads' own equilibria and all thirty
two-sided rate samples. All singular profile definitions remain fixed,
including the original upper cubic tails and the two quadratic cusps;
the spaces are genuinely nested. The maximum footprint E_phi jump
is obtained analytically over longitude from both real m=6 phases.

.. list-table:: Joint trial-space convergence
   :header-rows: 1
   :widths: 36 14 25 25

   * - Current / closed / cap / upper degree
     - States
     - Reference jump (V/m)
     - Response jump (V/m)
   * - 24 / 64 / 32 / 128
     - 672
     - 4.4061e-11
     - 2.5317e-11
   * - 28 / 96 / 48 / 160
     - 888
     - 1.1836e-11
     - 6.5242e-12
   * - 32 / 128 / 64 / 192
     - 1104
     - 3.7555e-12
     - 2.6380e-12

These are maxima over the complete dynamics, not only equilibrium.
The initial equilibrium's worst jump decreases from 1.36e-12 to
3.09e-14 to 8.99e-16 V/m. Magnetic-energy-norm state and rate increments
also shrink. Full-space replay agrees with the original parent to
6.15e-16 in its peak-normalized state norm and 7.46e-13 for rates.
These explanatory norms do not replace the finite-area budgets.

The :download:`finite-area current/electric measurements
<../validation/mage_lifted_joint_observables_2026-10-09.json>` use the
unchanged C2 windows, original frozen scales, all times, both total
solutions and their correction. Longitude integration retains both
actual phases exactly; observer quadrature is independently refined
through 32/48/64. Each state increment includes the sum of the two
histories' observer uncertainties.

.. list-table:: Worst four-field increments including observer uncertainty
   :header-rows: 1
   :widths: 20 25 25 30

   * - Latitude half-width
     - 672 to 888 states
     - 888 to 1104 states
     - Unchanged limit
   * - 2 degrees
     - 0.097967%
     - 0.079841%
     - 0.25% of frozen scale
   * - 5 degrees
     - 0.098662%
     - 0.044929%
     - 0.25% of frozen scale

All 256,320 increment checks pass. The largest observer uncertainty
is 8.61e-9 of its frozen scale, below the separate 1e-4 allowance.
This establishes useful finite-area convergence of K_theta, K_phi,
E_theta and E_phi on this nested ladder. It does not prove a zero
interface jump, qualify the separately reconstructed Br, or replace
the single-coordinate refinements and separately finer combined
parent required by the contract. The new native volume Faraday check
and other load/sector qualifications remain independent obligations.

Reproduce the saved system and the nested four-field audit with fresh
output paths::

   python -m scripts.tools.check_lifted_upper_space \
     --degrees 192 --quadratic-cusp --cusp-energy-degree 5120 \
     --save-system --output SYSTEM.json
   python -m scripts.tools.check_lifted_subspaces SYSTEM.npz \
     --output JOINT.json
   python -m scripts.tools.check_lifted_observables JOINT.npz \
     --output OBSERVABLES.json

The :download:`joint audit sources
<../validation/mage_lifted_joint_sources_2026-10-09.tar.gz>` record
the scripts and numerical helpers used for these experiments. The
ordinary curved Simulation remains disabled.

Normal-field observer qualification on the joint histories (2026-10-09)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The separate magnetic observer reconstructs B_r from the actual lower
regional trace, the independent upper trace and both current-potential
lifts. The zero-normal current field contributes no additional normal
trace. The magnetic state, not the electric equation or a time
difference, supplies this observable. Both actual m=6 phases and the
original finite-area kernels and frozen scales are retained.

The :download:`first normal-field observer
<../validation/mage_lifted_joint_Br_2026-10-09.json>` deliberately
retains a failed diagnostic control. All 5-degree measurements pass,
but 26 of the 32,760 two-degree increment checks fail once diagnostic
uncertainty is included. The underlying two solved-state increments
are 0.227857% and 0.108764% of their frozen scales, below the unchanged
0.25% limit. The largest combined diagnostic uncertainty, however,
is 0.050468%, above its separate 0.01% allowance.

Independent controls identify the cause. The degree-2048 to degree-4096
normal-field change dominates; its 0.050467% maximum is reduced to
0.000732% for degree 4096 to 5120. The projection-quadrature and observer
increments are much smaller. The worst diagnostic occurs in the sine
phase of the 2-degree polar window, where the original response B_r
scale is 8.95e-15 T. That small but nonzero scale is **not** replaced
by a floor. This is an unresolved magnetic-evaluation control, not a
failed ODE solve or evidence that the governing physics needs changing.

The next run refines that same cutoff ladder to 3072/4096/5120 while
keeping the solved states, final evaluator and all error budgets fixed.
The high degrees belong to the diagnostic continuation, not to the
1104 evolved state coordinates. Both the first failure and the
:download:`refined observer source
<../validation/mage_lifted_magnetic_observer_sources_2026-10-09.tar.gz>`
are retained; a finer result does not rewrite the first report.

That :download:`refined normal-field measurement
<../validation/mage_lifted_joint_Br_refined_2026-10-09.json>` now
completes and passes all 64,080 state-increment comparisons. Every
common finest measurement is bitwise equal to the first observer's;
the trajectory and final evaluator have not changed. The additional
cutoff level resolves the diagnostic uncertainty left by the too-coarse
degree-2048 evaluation. The two-degree magnetic increments including
uncertainty are 0.236024% and 0.116935%; the five-degree values are
0.072564% and 0.033027%. All are below the original 0.25% limit.
The maximum combined diagnostic uncertainty is 0.004196% at two degrees
and 0.000001184% at five degrees, both below the separate 0.01% allowance.

Together with the four-field audit, all **320,400** finite-area
state-increment measurements pass on this joint nested ladder. The
normal observer independently controls regional projection at orders
4096/6144/8192, magnetic continuation at degrees 3072/4096/5120 and
measurement quadrature at orders 64/96/128. Neither input smoothing
nor additional evolved coordinates are introduced. Source/Green
errors, independent coordinate-family re-solves and the separately
finer combined parent still need their own qualification.

Reproduce this scoped magnetic audit with a fresh output path::

   python -m scripts.tools.check_lifted_magnetic_observables JOINT.npz \
     --normal-degrees 3072 4096 5120 --output MAGNETIC.json

The focused NumPy/JAX and symbolic regression run passes all 379 tests;
Ruff and the strict Sphinx build also pass. These tests and the native
observer study do not complete the volume/interface or full-model gates.

.. _gap-lifted-volume-faraday:

First enriched volume-Faraday result and fixed-scale audit (2026-10-09)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :download:`full dynamic volume calculation
<../validation/mage_lifted_volume_faraday_Q8_F32_I64_2026-10-09.json>`
now completes on the same enriched trajectory. It includes both total
loads, all thirty samples and the original four volume probes. It
compares the saved ODE magnetic rate with an independently spatially
differentiated, ribbon-reconstructed electric field. It does not time
difference the trajectory, impose the volume curl equation on E, or
subtract an estimated Faraday defect.

The largest vector Faraday residual is 1.219e-16 T/s, while the maximum
sampled magnetic-rate component is 1.391e-10 T/s. The maximum independently
predicted seed-transport defect has components below 3.323e-18 T/s.
The difference between that prediction and the measured volume residual
is retained, not treated as zero. The same volume field has a maximum
Ampere vector defect of 2.673e-26 T/(s m), compared with the separately
evaluated aligned-current rate. These probes do not intersect the
singular sheets; interface equations remain a different test.

The :download:`fixed-scale summary
<../validation/mage_lifted_volume_summary_2026-10-09.json>` applies the
original per-probe scales from the earlier frozen volume budget, without
transferring that history's acceptance result. Maximum residual fractions
are 7.286e-7 for Faraday, 2.717e-9 for Ampere and 3.717e-10 for divergence.
The correction is checked separately after both totals. The largest
Faraday residual occurs during evolution, not at initial equilibrium.

Some raw instantaneous-relative diagnostics are large in equilibrium,
because the magnetic rate is almost zero. The equilibrium Faraday defect
is nevertheless below 6.152e-11 of its original peak-in-time pilot scale.
No sample is omitted, no equilibrium rate is overwritten with zero, and
no denominator floor is used. The independent :download:`summary script
<../validation/mage_lifted_volume_summary_2026-10-09.py>` retains dimensional
sides, residuals, source hashes and the fixed scales.

This is a **single-rule result**, not a completed volume pass. Its ribbon
order is eight per angular interval, with sixteen intervals, and its
fourth-order spatial derivative step is 4e-4 radians/fractional radius.
Orders twelve and sixteen now refine the ribbon integral independently.
At order sixteen, derivative steps 1.6e-3, 8e-4 and 4e-4 form a second
control ending at the same final evaluator. Larger starting steps test
truncation before demanding cancellation-prone tiny differences. All
probe offsets stay inside the gap and away from its separating sheets.
The original magnetic-only smaller-step evidence remains recorded.

The running refinements raise only the existing exact-coordinate current
cache capacity from 256 to 2048 points, allowing reuse across derivative
stencils. This changes storage and setup work, not the field, quadrature,
current coordinates or equations. Cold/warm, bounded-cache and Fourier
reuse tests pass with NumPy and JAX. The :download:`refinement sources
<../validation/mage_lifted_volume_refinement_sources_2026-10-09.tar.gz>`
retain that driver version; the original seed-diagnostic archive preserves
the completed order-eight run. Field-source/image controls and interface
checks remain unqualified by this single-rule result.

.. _gap-lifted-restart:

Enriched checkpoint restart and event-side checks (2026-10-09)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :download:`restart audit
<../validation/mage_lifted_restart_2026-10-09.json>` uses the exported
1104-coordinate system without refactorization, truncation or a new
equilibrium solve. Five checkpoints include early and late interval
midpoints and exact input knots. Both total states, their difference,
the prepared forcing and the native timestamps are retained. Persisted
initial arrays round-trip exactly. Both saved copies of the magnetic
state at each interior input knot are also bitwise identical.

Restarting inside an interval retains that interval's held forcing.
At an input knot, restart begins with the right-hand forcing; the
incoming left-hand rate belongs to the preceding trajectory. Every
subsequent left/right sample is checked against the original recorded
input-interval index. The maximum state error is below 9.97e-16 of
the fixed parent peak magnetic-energy norm; the maximum rate error
is below 1.64e-12 of its corresponding fixed peak scale. All five
restarts pass the declared 1e-10 replay tolerance for both totals and
their correction. No instantaneous near-zero denominator is used.

The :download:`reproduction script
<../validation/mage_lifted_restart_2026-10-09.py>` and
:download:`persisted restart arrays
<../validation/mage_lifted_restart_2026-10-09.npz>` retain the checks.
This validates experimental checkpoint replay and clock handling,
not the ordinary curved Simulation workflow or any missing spatial
equation. That workflow remains disabled pending the physics gates.

.. _gap-lifted-global-surface:

Independent whole-sphere lower Faraday modes (2026-10-09)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :download:`global surface audit
<../validation/mage_lifted_surface_modes_2026-10-09.json>` compares
the magnetic normal rate with the weak surface curl of the sheet E.
It includes every degree from 6 through 3072 in both real m=6 phases,
both totals and their correction, and all thirty rate samples.
These include many tests outside the evolved potential spaces.
Other Fourier sectors and the monopole are absent by this pilot's
exact invariant-sector restriction, not newly validated native cases.

The magnetic side projects the actual regional potential rate and
adds the saved current lifts and smooth image terms from this same
enriched trajectory. The electric side integrates the constitutive
sheet field against rotated test gradients. No temporal difference,
projected evolution equation or fitted residual determines either
side. Integrating by parts retains the distributional contribution
from a tangential electric jump; omitting the interface from a
classical pointwise derivative cannot make this check pass.

.. list-table:: Bandwise surface RMS over the complete history (T/s)
   :header-rows: 1
   :widths: 22 26 26 26

   * - Degree band
     - Reference residual
     - Response residual
     - Largest quadrature uncertainty
   * - 1--384
     - 1.563e-19
     - 1.551e-19
     - 8.318e-22
   * - 385--1536
     - 3.697e-19
     - 3.698e-19
     - 5.832e-21
   * - 1537--3072
     - 8.415e-19
     - 8.419e-19
     - 1.548e-20

Each number is the maximum over time and the two separately retained
real phases, not their cancellation. The diagnostic uses three
integration orders, 4096/6144/8192. Uncertainty is the sum of the two
physical sides' independently measured quadrature increments, taking
the larger of each side's final two increments. The magnetic source
and image errors are **not** included in that quadrature estimate.

For orientation only, the high-band residual plus quadrature uncertainty
is at most 0.010577% of its current-history peak physical-side scale.
That is **not** the contract's original frozen pilot scale. This report
therefore asserts neither a frozen-budget pass nor a full G3 pass.
It adds an independently integrated global equation check to the local
probe and finite-area evidence, with all signed coefficients saved in
the :download:`surface arrays
<../validation/mage_lifted_surface_modes_2026-10-09.npz>`.

Manufactured tests recover both phases of the harmonic curl eigenvalue,
annihilate curl-free fields, and detect two line sources in a field with
zero off-interface curl. The native quadratures also recover a known
harmonic projection to within 1.38e-11. The focused suite passes all
438 tests, including the NumPy/JAX paths and symbolic identities.
Reproduce with a fresh output path::

   python -m scripts.tools.check_lifted_surface_modes --output SURFACE.json

The :download:`surface and restart audit sources
<../validation/mage_lifted_surface_audit_sources_2026-10-09.tar.gz>`
preserve the executed scripts and their supporting tests. No model
equation, boundary law, evolved state or solver cutoff changed.

.. _gap-lifted-independent-refinement:

Independent coordinate-family checks expose polar Br sensitivity (2026-10-09)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Four separate nested Galerkin ladders now hold three coordinate families
fixed while refining the fourth. Each reaches the identical original
1104-coordinate parent state and rate. Their common final observations
are also bitwise identical. The :download:`combined audit
<../validation/mage_lifted_independent_summary_2026-10-09.json>` recomputes
the five-field acceptance comparisons from the signed saved arrays,
retaining both totals, their correction, both real m=6 phases and the
complete two-sided clock. Original dimensional scales are unchanged.

.. list-table:: Largest successive increment plus observer uncertainty
   :header-rows: 1
   :widths: 26 26 24 24

   * - Refined family
     - Degree ladder
     - 2-degree windows
     - 5-degree windows
   * - Current
     - 24 / 28 / 32
     - 0.079893%
     - 0.043148%
   * - Closed potential
     - 64 / 96 / 128
     - 0.061509%
     - 0.030225%
   * - Cap potential
     - 32 / 48 / 64
     - 0.008629%
     - 0.000057%
   * - Upper potential
     - 128 / 160 / 192
     - **0.514648%: fails**
     - 0.098344%

The unchanged per-increment limit is 0.25% of each frozen scale.
Across these ladders there are 1,281,600 deterministic comparisons,
of which 84 fail. All observer-uncertainty checks pass. Counting
comparisons is not a statistical confidence argument: the localized
failures matter even though most measurements pass.

Every failure is in the final upper-degree increment, in the sine
phase of B_r near colatitudes 2, 4 or 178 degrees. They affect the
total reference or total response, not the correction. At the worst
response measurement the values for upper degrees 128/160/192 are
-8.85636e-15, -8.85929e-15 and -8.90461e-15 T. The last change is
4.53208e-17 T against an unchanged scale of 8.94828e-15 T. The two
observer errors are about 3.66e-19 T each, much smaller than that
state change. This is **not** fixed by finer diagnostic quadrature,
an equilibrium denominator floor, or discarding a small component.

The previous joint ladder had partially cancelling changes. Its pass
does not override this separate failure. The maximum analytic
footprint jump, meanwhile, is mainly improved by the closed/cap
potential spaces: the cap ladder reduces it from 1.618e-10 to
8.393e-12 to 3.756e-12 V/m. Current-only refinement leaves it nearly
unchanged; upper-only refinement slightly increases it. Not every
sequence is monotone, and no asymptotic convergence rate is claimed.

The next re-solve extends the upper harmonics through 192/256/384
while retaining both original quadratic cusps and all their energy
cross terms. Their physical profiles remain orthogonalized against
degree 192; redefining them at each cutoff would confound the trial
space comparison. Replaying degree 192 checks the original candidate
before interpreting higher-degree results. This failure and its
original source archive remain preserved regardless of the outcome.

The :download:`independent audit sources
<../validation/mage_lifted_independent_sources_2026-10-09.tar.gz>` and
:download:`combined comparison script
<../validation/mage_lifted_independent_summary_2026-10-09.py>` reproduce
the separate controls. No physics change or relaxed acceptance budget
has been made.

.. _gap-lifted-finer-upper:

Finer upper-space re-solves resolve the polar sensitivity (2026-10-09)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :download:`192/256/384 upper-space re-solves
<../validation/mage_lifted_upper_harmonics_with_cusp_2026-10-09.json>`
now complete with 1104, 1232 and 1488 evolving coordinates. Both original
quadratic profiles remain fixed, as do the lower/current spaces, input,
loads and clock. All cusp/harmonic magnetic-energy cross terms and
upper-work cross terms are included. No orthogonalization cutoff,
regularization or boundary-model change is added.

The degree-192 physical energy factor and prepared forcing are bitwise
identical to the original candidate. Wider work-matrix products introduce
rounding-level differences in the generator: its relative Frobenius
difference is 1.37e-18. The original state and rate replay errors are
below 2.27e-16 and 1.16e-13 of the fixed peak magnetic-energy norms.
The :download:`observer export
<../validation/mage_lifted_upper_finer_histories_2026-10-09.json>` records
these checks. It only permutes/pads the complete states into a common
space; no new harmonic is discarded or projected into the smaller parent.
Even their small direct contribution to lower B_r is explicitly retained.

The :download:`five-field fixed-budget summary
<../validation/mage_lifted_upper_finer_summary_2026-10-09.json>` passes
every finite-area comparison, on both totals and their correction,
both m=6 phases and every native sample. Its limits and scales are
unchanged from the failed coarser study.

.. list-table:: Upper-space increments including observer uncertainty
   :header-rows: 1
   :widths: 26 22 26 26

   * - Fields
     - Half-width
     - 192 to 256
     - 256 to 384
   * - B_r
     - 2 degrees
     - 0.008444%
     - 0.008387%
   * - B_r
     - 5 degrees
     - 0.000004922%
     - 0.000002338%
   * - K_theta, K_phi, E_theta, E_phi
     - 2 degrees
     - 0.000040241%
     - 0.000133309%
   * - K_theta, K_phi, E_theta, E_phi
     - 5 degrees
     - 0.000017466%
     - 0.000059692%

All values are below the 0.25% increment limit, and observer uncertainty
passes its separate 0.01% limit. The direct degree-192 to degree-384
comparison, including both observer errors, is below 0.008454% for Br
and 0.000132% for the other four fields, below its 0.5% allowance.
At the two-degree polar Br measurements the quoted fine increments
are mostly the conservative sum of observer errors, not state change.

This supports **retaining the original degree-192 candidate**. It does
not require transferring equation results to the finer trajectories.
The earlier 160-to-192 failure was real coarse-space sensitivity; its
84 failed comparisons remain recorded. Neither reducing the step sizes
below degree 192 nor loosening the budget was used to obtain this result.
The separately *combined* finer parent and remaining physics gates are
still required; an upper-only refinement is not that combined check.

The :download:`upper-refinement sources
<../validation/mage_lifted_upper_finer_sources_2026-10-09.tar.gz>`,
:download:`complete-coordinate export script
<../validation/mage_lifted_upper_export_2026-10-09.py>` and
:download:`budget reproduction script
<../validation/mage_lifted_upper_finer_summary_2026-10-09.py>` preserve
this sequence. The follow-up energy/trace/observer regression suite
passes all 193 tests after extending the harmonic/cusp audit.

.. _gap-lifted-interface-current:

Independent interface limits and connected current transport (2026-10-09)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

These checks use the original 1104-state quadratic-enriched history,
not the rounded replay or finer upper-space re-solves. Both totals,
their correction and all thirty rate samples are retained. They change
no state, input, boundary law, physical equation or acceptance budget.

The :download:`one-sided interface audit
<../validation/mage_lifted_interface_audit_2026-10-09.json>` evaluates
the actual sheet electric field on either side of both footprints,
at both real Fourier phases. Angular distances range from 1e-3 to
1e-10 radians; these are diagnostic probe distances, not an assumed
sheet thickness. The independently computed analytic jump is about
3.76e-12 V/m for the reference and 2.64e-12 V/m for the response.
The maximum discrepancy between the finite-distance field difference
and this analytic jump decreases from 3.82e-7 to 2.39e-13 V/m.
Three source quadrature orders, 64/128/256, change the separate
electric sides by a combined estimate below 1.42e-17 V/m.
No extrapolation to a zero jump is used.

For an increasing-theta jump J at theta_c, its lower-surface curl
contains J delta(theta-theta_c)/a. Its weak moment against a real
harmonic P_l^m(theta) cos(m phi), divided by pi, is therefore

.. math::

   {\sin\theta_c\over a}P_\ell^m(\theta_c)J_m.

The sign, spherical measure, Fourier phases and arbitrary trailing
experiment axes are tested against direct weak integration of a
piecewise electric field whose classical off-interface curl is zero.
The audit keeps each hemisphere's signed line-source coefficients
through degree 3072. Their largest high-band RMS is 5.13e-18 T/s,
whereas the corresponding total weak residual is at most 8.42e-19 T/s.
This is permitted cancellation between regular and line-source moments
in a finite test space, **not** evidence that the line source vanished.
The analytic jump's convergence remains a distinct obligation. Neither
this limit check nor the finite-band weak norm qualifies the entire
separating surface or the upper grazing circle.

The :download:`native source-transport audit
<../validation/mage_lifted_current_transport_2026-10-09.json>` checks
four northern upper-terminated, four southern upper-terminated and
four closed segments at nine positions each, including the closed
apex. It evaluates the same ordinary current source used by the
volume Ampere audit, including the terminating modes' volume part.
It checks both the magnetic state and its ODE rate. For
f=a sin²(theta)/r and j=alpha B0,

.. math::

   j_r r^2\left|{d\cos\theta\over df}\right|
     ={M\over a}\operatorname{sign}(\cos\theta)\alpha.

The actual endpoint j_r values, radii and coordinate Jacobians are
evaluated independently and assigned the gap's outward normals.
Their two fluxes cancel to within 7.96e-14 of fixed peak current
scales. Alpha, obtained from :math:`j\cdot B_0/|B_0|^2` without dividing by
B0r at the apex, varies by at most 1.57e-13 of those alpha scales
along any segment. These are source/geometry construction identities,
not a substitute for independently differentiating magnetic fields.
Their 1e-9 roundoff-level test tolerance does not replace the frozen
physical residual budgets or establish new native-sector coverage.

The separate manufactured current test retains the delta-sheet current
that cannot be sampled by a pointwise alpha operator. For the terminating
primitive F=a beta (f/f_c)^p sign(cos(theta)), each cap carries outward
volume current a beta/mu0 per longitude. The separating half-sheet
returns that current. At the upper equator, the two half-sheet traces
coincide and their radial line currents **add**, giving -2a beta/mu0;
they do not disappear because the field is tangent to the sphere.
Direct integration of the volume source and one-sided magnetic
circulations verify this with both NumPy and JAX, including nonzero
Fourier phases. No extra magnetospheric state or finite-width sheet
is introduced.

Reproduction uses the :download:`interface driver
<../validation/mage_lifted_interface_audit_2026-10-09.py>`,
:download:`current-transport driver
<../validation/mage_lifted_current_transport_2026-10-09.py>` and
:download:`source archive
<../validation/mage_lifted_interface_current_sources_2026-10-09.tar.gz>`.
Both drivers run from the repository root with ``PYTHONPATH=.:src:../kompe/src``;
their JSON records hash inputs and implementation sources, and companion
NPZ files retain the signed fields, fluxes and line-source coefficients.
The focused interface/current/segment/symbolic suite passes 189 tests,
including NumPy and JAX. Ruff formatting/checks and strict Sphinx pass.
The ordinary curved Simulation remains disabled pending the remaining
common-field, interface, state-space and native-workflow gates.

.. _gap-current-layer-performance:

Selected-coordinate volume evaluation (2026-10-09)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Profiling the independent volume audit identified expensive evaluations
of unused current coordinates and Coulomb Fourier kernels. The native
m=6 trajectory uses 202 of the full 1312 volume/paired-sheet/grazing
coordinates. Its evaluator now explicitly selects those columns before
source integration. Real Fourier phase partners required for longitude
rotation and the grazing modes' volume current are retained. The kernel
evaluates the requested orders and their derivative's adjacent orders.
No source point, quadrature node, near-ring formula, image degree,
state trajectory, rate, physical equation or tolerance was changed.

The :download:`performance/equivalence record
<../validation/current_layer_performance_2026-10-09.json>` compares the
preserved old implementation with the selected evaluator at all four
existing off-interface volume probes. Each uses flux/surface/image
quadrature orders 32/160/64 and remote-image degree 64. Cold evaluation
takes 3.84--4.41 seconds instead of 9.09--11.04 seconds, a 2.20--2.56-fold
speedup (2.41-fold for the four combined). Warm repeated evaluations
take 0.094--0.150 milliseconds. These are current-field timings, not
end-to-end validation timings or GPU benchmarks. The adaptive potential
integrals and independent spatial derivatives remain separate costs.

Applied to every saved rate in both total histories, the largest
old/new current-field difference is 3.11e-26 T/s; the largest difference
relative to a probe's peak rate is 1.19e-13. Operator-array differences
are below 9.86e-16. These roundoff comparisons establish evaluation
equivalence, not accuracy of the chosen quadratures or model validity.
The ongoing order-16 curl-of-E run retains its original imported code;
the optimization does not change its in-flight calculation or provenance.

The :download:`benchmark driver
<../validation/current_layer_performance_2026-10-09.py>` accepts the
directory obtained by unpacking the :download:`old source archive
<../validation/current_layer_baseline_sources_2026-10-09.tar.gz>`.
It explicitly binds the old helper to the old kernels, records source
hashes and preserves both operator arrays in the companion NPZ.
The :download:`selected-evaluator source archive
<../validation/current_layer_selected_sources_2026-10-09.tar.gz>`
preserves the optimized implementation and tests.
Tests cover near/far/axis Coulomb kernels, arbitrary column ordering,
one-phase requests, repeated columns, volume-only, sheet-only and
grazing-only selection, batched rates, adjoints and exact cache reuse
with NumPy and JAX. Independent quadrature, manufactured-field and
conservation tests remain separate from these equivalence checks.

The :download:`native magnetic derivative replay
<../validation/mage_lifted_volume_magnetic_selected_2026-10-09.json>`
repeats all thirty samples and both totals at derivative step 0.0004.
Compared with the magnetic sides saved by the :download:`old Q12 audit
<../validation/mage_lifted_volume_faraday_Q12_F32_I64_2026-10-09.json>`,
the maximum magnetic-rate change is 3.88e-26 T/s, curl change is
4.14e-29 T/(s*m), and divergence change is 4.39e-29 T/(s*m).
The independently evaluated Ampere source is bitwise unchanged.
Including the correction, maximum residual fractions on the existing
frozen scales remain 2.72e-9 for Ampere and 3.73e-10 for divergence.
This is an evaluation-equivalence replay at one derivative step, not
a fresh three-level uncertainty qualification or a new curl-of-E run.
All 61 current-reconstruction tests pass on NumPy; focused kernel,
selection, local-identity, adjoint and compilation checks pass on JAX.
Ruff formatting/checks and strict Sphinx also pass.

To reproduce the derivative replay, run from the repository root with
the same single-thread settings and ``PYTHONPATH`` as the benchmark::

   python -m scripts.tools.check_lifted_endpoints \
     docs/validation/mage_boundary_lifting_energy_refinement_2026-10-08.npz \
     --upper-extension docs/validation/mage_lifted_quadratic_E5120_2026-10-08.npz \
     --upper-degree 192 --normal-degrees 5120 --derivative-steps 0.0004 \
     --newton-tolerance 1e-8 --volume magnetic --flux-order 32 \
     --surface-order 160 --image-order 64 --image-degree 64 \
   --current-cache-size 2048 --output /tmp/current-layer-magnetic-replay.json

.. _gap-lifted-volume-controls:

Completed ribbon and derivative volume controls (2026-10-09)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :download:`order-16 volume Faraday audit
<../validation/mage_lifted_volume_faraday_Q16_F32_I64_steps_2026-10-09.json>`
has completed, using its original imported evaluator. It took 21152
seconds (5 hours 52 minutes). This is a completed run, not an estimate.
It retains the same thirty two-sided rate samples, both total loads
and four volume probes as the order-8 and order-12 reports.

At derivative step 0.0004, the largest vector Faraday residual across
the probes and samples is:

.. list-table:: Residual norms in T/s
   :header-rows: 1

   * - Ribbon order
     - Reference total
     - Response total
     - Correction
   * - 8
     - 1.21864e-16
     - 1.21723e-16
     - 1.61335e-18
   * - 12
     - 2.84933e-17
     - 2.84459e-17
     - 3.21057e-19
   * - 16
     - 1.30695e-17
     - 1.30584e-17
     - 1.32291e-19

The :download:`control summary
<../validation/mage_lifted_volume_controls_2026-10-09.json>` uses the
original pilot's frozen physical scales, not the much smaller residuals
or equilibrium rates. For each physical equation side, it takes the
larger of the two consecutive refinement increments. It sums the
uncertainties of the sides and of the two named controls: ribbon orders
8/12/16 and derivative steps 0.0016/0.0008/0.0004. No extrapolated
convergence order or cancellation between equation sides is assumed.

The maximum combined residual-plus-uncertainty fractions are 9.04e-7
for Faraday, 6.64e-7 for Ampere, 1.63e-7 for divergence and 5.13e-18
for ideality. All 360 probe/sample/state checks of each equation pass
the unchanged 0.001 combined budget and 0.0001 uncertainty-only budget
**for these two controls**. The :download:`summary driver
<../validation/mage_lifted_volume_controls_2026-10-09.py>` checks shared
input/source identities and geometry before comparing the physical
sides. Q8's driver differs only by the subsequently added cache-size
option; Q12 and Q16 recorded identical sources.

This does not qualify current-source integration, sheet-surface or
nearest-image integration, remote-image truncation, potential errors,
or the distributional interfaces. The separate flux-order-16 and -24
curl-of-E runs have now completed in 2695 and 3746 seconds. Comparing
orders 16/24/32 with the same physical-side increment rule qualifies
Ampere, divergence and ideality for this source control. Faraday's
maximum estimated source uncertainty is 0.016585%, exceeding the
separate 0.01% uncertainty budget. Its residual plus uncertainty is
below the 0.1% combined budget; that does not override the failed
uncertainty-only condition. This coarse-path failure is retained.

The largest Faraday physical-side change falls from 1.81e-15 T/s
between orders 16 and 24 to 8.87e-18 T/s between 24 and 32. The small
residual alone would have hidden the larger changes in the two sides.
The :download:`order-16 report
<../validation/mage_lifted_volume_faraday_Q16_F16_I64_2026-10-09.json>`
and :download:`order-24 report
<../validation/mage_lifted_volume_faraday_Q16_F24_I64_2026-10-09.json>`
retain the full signed fields and unchanged source current. These runs
use the earlier selected-current evaluator, while the order-32 baseline
uses the original evaluator. Their mathematical representation is the
same; the completed magnetic equivalence replay is documented below.

The :download:`source-order-48 run
<../validation/mage_lifted_volume_faraday_Q16_F48_I64_optimized_2026-10-09.json>`
and :download:`same-order-32 replay
<../validation/mage_lifted_volume_faraday_Q16_F32_I64_optimized_2026-10-09.json>`
using the latest optimizations completed in 4746 and 3282 seconds.
The replay checks the complete electric-field/curl calculation against
the old order-32 report. The maximum component changes are 1.09e-19
V/m for E and 2.95e-23 T/s for curl(E), consistent with roundoff and
its amplification by differentiation. The magnetic-rate difference
is at most 3.88e-26 T/s and the independently evaluated current source
is bitwise unchanged. An evaluator change is therefore not silently
counted as source-quadrature convergence.
The history, both totals, all thirty rate samples, ribbon order 16,
derivative step 0.0004, surface/image orders 160/64, image degree 64,
and Newton tolerance 1e-8 are unchanged. The :download:`launch sources
<../validation/mage_lifted_flux_refinement_optimized_sources_2026-10-09.tar.gz>`
preserve both PynaMIT and Kompe implementations. The driver now saves
sampled-point counts after a batch when at least a minute has elapsed;
these are progress records, not completed or resumable field results.

The 24/32/48 comparison retains all thirty samples, both totals and
their correction, with the same original frozen scales. The two new
reports have identical source hashes. The comparison uses the same
maximum-consecutive-increment rule on each physical side as the
earlier controls. Every one of the 360 probe/sample/state checks for
each equation passes the uncertainty-only limit 1e-4 and the combined
limit 1e-3 for this source-flux quadrature control:

.. list-table:: Maximum fractions of the original frozen physical scales
   :header-rows: 1

   * - Equation
     - Source uncertainty
     - Residual plus source uncertainty
   * - Faraday
     - 1.109e-7
     - 1.467e-7
   * - Ampere
     - 1.641e-9
     - 3.791e-9
   * - Divergence
     - 1.077e-8
     - 1.211e-8
   * - Ideality
     - 3.843e-18
     - 6.404e-18

The largest Faraday residual at order 48 is 6.00e-18 T/s. Fine-level
increments are not monotone: the larger physical-side changes are
8.87e-18 and 1.86e-17 T/s for 24-to-32 and 32-to-48, respectively.
Both remain well inside the fixed budget; no asymptotic rate or exact
pointwise solution is claimed. The failed coarse ladder is not deleted.
These new estimates terminate at source order 48, while the earlier
ribbon and derivative controls terminate at 32. Their separate passes
are not silently combined into a common-final-configuration volume
acceptance. Sheet-surface, image and potential controls, distributional
interfaces, state-space refinement and broader native coverage remain.
The ordinary curved Simulation remains disabled.

.. _gap-harmonic-selection-performance:

Reuse harmonic and image setup (2026-10-09)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The next evaluator change removes repeated setup, without changing
the field representation. Kompe can evaluate an explicitly selected
set of SH columns: its normalized recurrence visits their degree
ancestors and diagonal seeds, omitting unrelated longitude orders.
Values and angular derivatives share the computed Legendre functions.
The default full-basis path is unchanged; SciPy selection retains the
provider's full-table algorithm. This is an explicit CPU setup
boundary returning arrays on the configured NumPy/JAX backend.

PynaMIT prepares each observation point's remote-image harmonic basis,
reflection factors and observation arrays once, reusing them for all
flux sheets. The lifted potential evaluator likewise combines the
regular and irregular harmonic coefficients once, rather than mapping
fixed potential traces to normal fields and inverting that map again
at every probe. It selects exactly nonzero coefficients across all
trailing history axes; it introduces no small-coefficient cutoff.
The direct regional lower-sheet integral and its error estimate remain
separate, so no near-boundary field is replaced by a smooth expansion.

The :download:`current-field benchmark
<../validation/current_layer_image_reuse_performance_2026-10-09.json>`
keeps flux/surface/image orders 32/160/64 and image degree 64 at the
same four probes. Cold evaluation now takes 2.76--3.61 seconds versus
10.55--13.02 seconds for the preserved original evaluator: a
3.61--3.82-fold speedup. Across every saved rate, the largest change
remains 3.11e-26 T/s. This measures current-field evaluation only,
not the end-to-end curl-of-E audit or a GPU workload.

The :download:`magnetic derivative replay
<../validation/mage_lifted_volume_magnetic_harmonic_selection_2026-10-09.json>`
with both optimizations completes in 102.43 seconds. Against the old
order-12 audit, the largest magnetic-rate change is 3.88e-26 T/s;
curl and divergence changes are at most 4.10e-29 and 4.39e-29
T/(s*m), respectively. The independently evaluated current source
is bitwise unchanged. This is a same-resolution equivalence check,
not a new uncertainty qualification. The in-flight source-control
runs retain their earlier imported evaluator and are not affected.

The :download:`implementation archive
<../validation/current_layer_harmonic_selection_sources_2026-10-09.tar.gz>`
preserves the exact PynaMIT and Kompe sources and benchmark driver
used for these results. The contemporaneous JSON records hash the
PynaMIT sources but did not yet hash Kompe; subsequent driver records
include its SH implementation explicitly. Tests compare selected
values, derivatives, polar limits, batched operator actions and
adjoints on NumPy and JAX, including independent Cartesian degree-one
fields. The lifted-field test independently solves the normal-field
boundary problem at both spheres and at mixed interior radii. An
image-setup test verifies one basis per observer, not per flux sheet.
The broader interface suite exposed an unnecessary forwarding of the
new optional selection argument to existing subclasses. The default
path now retains their original method contract; all 324 focused
Kompe basis/operator/cache/transform tests pass. PynaMIT's 73-test
NumPy reconstruction suite and focused NumPy/JAX tests pass, including
the zero-correction and mixed-radius cases. Ruff checks/formatting and
strict Sphinx pass. These software checks do not replace the outstanding
physical-source and image convergence studies.

.. _gap-interface-loop-control:

Independent singular-interface diagnostic (2026-10-09)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The distributional transport argument in
:ref:`gap-distributional-transport` now has a numerical positive and
negative control using the actual dipole ribbon mapper, not only a
symbolic jump calculation. Set f=a*sin(theta)^2/r and f0=a/R. Two
ideal electric fields with zero magnetic rate are prescribed at the
lower sphere:

.. math::

   E_{\rm normal}=-H(f-f_0)\nabla f,\qquad
   E_{\rm tangent}=H(f-f_0)\frac{\cos(m\phi)}{r\sin\theta}
                  \widehat\phi.

The first is the gradient of a continuous, piecewise smooth scalar;
its jump is normal to the separating surface and its distributional
curl vanishes. The second is curl-free on either open side but has
an unmatched tangential electric jump. It deliberately violates seed
Faraday; geometric transport must retain, not repair, that defect.
These are controls for ideality and Faraday, not solutions of both
physical boundary loads.

At three interior radii in each hemisphere, the mapped field agrees
with the independently evaluated formula. Spatial curl probes away
from the separator vanish in both cases. Independent spherical contour
integrals straddling it instead give

.. math::

   \oint E_{\rm normal}\cdot d\ell=0,\qquad
   \oint E_{\rm tangent}\cdot d\ell
     =\pm\frac{2\cos(m\phi_c)\sin(m\Delta\phi)}{m}.

The sign follows the hemisphere's increasing-theta crossing. The
second result remains nonzero as the latitudinal half-width decreases
through 0.01, 0.001 and 0.0001 radians, while magnetic flux rate is
identically zero. This demonstrates why small classical volume
residuals cannot bound an unmatched interface line source. The test
does not assign a physical sheet thickness or extrapolate a native
jump to zero.

The eight NumPy/JAX cases retain both background polarities and
positive, negative and exactly zero batched amplitudes. The focused
ribbon, symbolic-physics and field-line-induction suite passes all
189 tests. The regression is
``test_ribbon_interface_loops_distinguish_normal_and_tangential_electric_jumps``
in ``tests/test_gap_impedance_ribbons.py``. This establishes a useful
independent diagnostic control, not the native distributional-interface
gate or full-model acceptance.

.. _gap-lifted-surface-control:

Direct source-sheet integration control (2026-10-09)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The magnetic source-sheet quadrature now has a completed independent
80/120/160 ladder. Source-flux order 48, nearest-image order 64,
remote-image degree 64, potential degree 5120, Newton tolerance 1e-8,
ribbon order 16 and derivative step 0.0004 are held fixed. Every
report has identical numerical-source and input hashes. Both totals,
their correction and all thirty two-sided rate samples are retained.
The new 80/120 runs took 2768.85 and 3899.32 seconds. The common
order-160 endpoint is the previously completed order-48 source report.

The :download:`comparison
<../validation/mage_lifted_surface_controls_2026-10-09.json>` and
:download:`reproducible driver
<../validation/mage_lifted_surface_controls_2026-10-09.py>` retain
every signed physical-side increment, the original frozen scales
and all 360 checks per equation. Each passes both the 1e-4
uncertainty-only limit and the 1e-3 residual-plus-uncertainty limit:

.. list-table:: Maximum fractions of the original physical scales
   :header-rows: 1

   * - Equation
     - Sheet-integration uncertainty
     - Residual plus this uncertainty
   * - Faraday
     - 1.428e-10
     - 3.739e-8
   * - Ampere
     - 1.016e-10
     - 2.770e-9
   * - Divergence
     - 4.073e-9
     - 5.740e-9
   * - Ideality
     - 3.843e-18
     - 6.404e-18

The :download:`order-80 report
<../validation/mage_lifted_volume_faraday_Q16_F48_S80_I64_2026-10-09.json>`,
:download:`order-120 report
<../validation/mage_lifted_volume_faraday_Q16_F48_S120_I64_2026-10-09.json>`
and :download:`order-160 report
<../validation/mage_lifted_volume_faraday_Q16_F48_I64_optimized_2026-10-09.json>`
qualify this source-sheet integration control at the fixed four
volume probes. They do not establish boundary or separating-sheet
trace convergence. No state coordinate, physical equation or
acceptance tolerance changed. Image, potential and common-final-rule
controls remain separate, as do the native-interface and remaining
state-space/coverage gates. The ordinary curved workflow stays disabled.

.. _gap-potential-linear-replay:

Reuse unchanged fields in potential controls (2026-10-09)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Changing the direct regional-potential integration tolerance does not
change the current-generated field, harmonic images, evolved history
or sheet electric law. Repeating their expensive evaluation is not
necessary. On the fixed geometry and quadrature, write the diagnostic
electric reconstruction as

.. math::

   E_q=T E_I+\mathcal R\dot b_q,\qquad
   \Delta E=\mathcal R(\dot b_q-\dot b_{\rm ref}),\qquad
   \Delta(\operatorname{curl}E)=D\mathcal R
      (\dot b_q-\dot b_{\rm ref}).

Here T is geometric seed transport, R is the magnetic ribbon integral
and D is the independent spatial derivative stencil. All are linear
and unchanged between evaluations. Only the direct lower-potential
contribution survives in the magnetic difference. Its replay uses
zero **change** in seed E, not a zero physical seed or modified
boundary law. The saved reference still contains the full current
field and both potential lifts. Relative errors and norms are not
linear quantities and are never added this way.

``scripts/tools/check_lifted_potential_controls.py`` uses this identity
to compare tolerances 1e-6, 1e-7 and the unchanged reference 1e-8.
It checks the saved source hashes, history, samples and physical
probes first, then preserves the reference's point batching as well
as its ribbon and derivative rules. Matching batching matters because
the direct adaptive integration shares work within each group of
points. The original frozen physical scales and side-wise increment
estimator are retained. This control does not qualify harmonic tails
or change the magnetic trajectory.

An independent NumPy/JAX regression compares full reevaluation with
linear replay using Cartesian degree-one solid harmonics, nonzero
seed E and positive, negative and zero batched amplitudes. Magnetic
rates, E, curls, divergence and transported seed defects agree within
2e-12 absolute and relative tolerance in this dimensionless test.
The complete ribbon, symbolic-physics and field-line-induction suite
passes 191 tests. This establishes diagnostic equivalence; native
potential-quadrature convergence is assessed separately from its
recorded tolerance ladder.

The native tolerance ladder now completes in 581.19 seconds for both
nonzero differences. The :download:`result
<../validation/mage_lifted_volume_newton_controls_2026-10-09.json>`
retains dimensional field differences, physical-side increments,
the unchanged reference residuals and all source hashes. All 360
probe/sample/state checks per equation pass. The maximum estimated
uncertainty fractions of the original frozen scales are 4.04e-15
for Faraday, 2.94e-14 for Ampere, 7.29e-15 for divergence and
2.08e-34 for ideality. The largest Faraday residual plus this control's
uncertainty is 3.74e-8 of its scale, below the unchanged 1e-3 limit.
The :download:`source archive
<../validation/mage_lifted_potential_control_sources_2026-10-09.tar.gz>`
preserves the driver, regression and reused potential/ribbon code.

The tolerance is passed to the adaptive integrator; these are not
three aliases for a fixed requested rule. Nevertheless, the measured
changes are roundoff-scale, so no asymptotic convergence rate or
rigorous quadrature bound is inferred. This excludes tolerance
sensitivity as an appreciable error at these probes and settings.
It does not qualify a shared representation error, the separate
potential-harmonic tails, or a near-interface trace. No physical field
is altered by the replay and no release gate is enabled.

.. _gap-lifted-image-control:

Nearest-image integration control (2026-10-09)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The Kelvin-image integration ladder 32/48/64 now completes with identical
numerical-source hashes, the same enriched history and the same final
source-order-48 evaluator as the sheet-surface control. Both totals,
their correction and all thirty two-sided rate samples are retained.
No magnetic field, physical load or evolved coordinate is changed.

The :download:`comparison
<../validation/mage_lifted_nearest_image_controls_2026-10-09.json>`
retains every physical-side increment and the original frozen scales.
All 360 checks per equation pass both unchanged budgets. Maximum
uncertainty fractions are 2.90e-10 for Faraday, 4.36e-12 for Ampere,
2.33e-13 for divergence and 3.85e-18 for ideality. Faraday's maximum
residual plus this uncertainty is 3.74e-8 of its frozen scale. These
are finite-difference estimates of numerical uncertainty, not rigorous
error bounds or a claimed asymptotic convergence rate.

``scripts/tools/check_lifted_volume_controls.py`` reproduces this
comparison with ``--refinement image_order`` followed by the
:download:`order-32
<../validation/mage_lifted_volume_faraday_Q16_F48_S160_I32_2026-10-09.json>`,
:download:`order-48
<../validation/mage_lifted_volume_faraday_Q16_F48_S160_I48_2026-10-09.json>`
and :download:`order-64
<../validation/mage_lifted_volume_faraday_Q16_F48_I64_optimized_2026-10-09.json>`
reports. The last report is also its positional reference. Supply
``--output`` with a new path. The tool rejects mixed histories,
source versions, probes, current sources, final evaluators and duplicate
controls. A regression confirms that changing cancelling physical
sides cannot pass solely because their summed residual is zero.

The :download:`joint surface/image comparison
<../validation/mage_lifted_surface_image_controls_2026-10-09.json>`
adds these two controls' uncertainties at their identical final
evaluator. All checks still pass; Faraday's maximum residual plus
their summed uncertainty is 3.74e-8 of the frozen scale. This is not
the sum of all outstanding volume controls.

This qualifies nearest-image quadrature only. The remote-image harmonic
tail is a separate control. Common source-order-48 ribbon and derivative
checks are running; the older order-32 estimates are not silently used
in their place. The native interface and release gates remain open.

.. _gap-lifted-potential-tail-control:

Potential-harmonic tail by linear replay (2026-10-09)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The same diagnostic reuse now tests harmonic cutoffs 3072/4096/5120.
Only the independent upper trace and both current-potential lifts
have coefficients in this range. The direct regional lower-sheet
field and its degree-1024 regular image are unchanged. The difference
from the fine reference is therefore exactly the negative omitted
harmonics, evaluated with both regular and irregular radial factors.
This is a field-evaluation control, not a re-solve or altered current
projection. No fitted residual is subtracted from the model.

The :download:`result
<../validation/mage_lifted_volume_potential_degree_controls_2026-10-09.json>`
completes in 10.01 seconds, retaining the same full current field in
the reference and both total rate histories. All 360 checks per
equation pass. Faraday's estimated uncertainty is at most 3.10e-7
of its frozen scale; residual plus uncertainty is at most 3.47e-7,
below the unchanged 1e-3 limit. The high-degree terms are exponentially
small at the four interior magnetic probes; the larger Faraday change
comes from their contribution along the near-boundary ribbons.
No exactness or uniform near-interface accuracy is inferred.

Reproduce with ``scripts/tools/check_lifted_potential_controls.py``:
use the lifted energy-refinement history, the common order-48 volume
reference, ``--upper-extension`` pointing to the quadratic-enriched
history, and ``--normal-degrees 3072 4096 5120``. Retain the default
original budget and provide a new output path. The driver verifies
the reference's exact numerical-source and input hashes before reuse.
An independent calculation has also checked the saved hashes, signed
increments, uncertainty estimates and every pass flag.

The new test in ``tests/test_regional_potential_field.py`` compares
full-reference plus replayed tail against a genuinely smaller SH
basis, including both boundaries, interior radii, both current lifts,
a nonzero unchanged free field, and signed/zero multidimensional
batches. Both backends pass at 3e-14 absolute and relative tolerance.
The complete regional-potential, ribbon, symbolic and field-line
suite passes 221 tests; the convergence-report suite passes 10.
The :download:`source archive
<../validation/mage_lifted_tail_image_sources_2026-10-09.tar.gz>`
preserves the updated drivers and regression tests. The earlier
Newton-only driver remains in its original, separate archive.

These checks establish two more controls on this fixed history.
They do not qualify the native interface, a finer joint solved space,
the other loads/sectors, the direct-source energy tails or the ordinary
Simulation workflow. No release gate is enabled by this record.

.. _gap-lower-image-tail-bound:

Analytic bound for the lower regular image (2026-10-09)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The fixed degree-1024 **regular image of the lower potential** is
different from the nonsmooth direct lower field, the upper potential,
both current lifts, and the current field's Kelvin/remote images.
Its convergence can be bounded without another expensive quadrature
ladder. Write rho=a/R and let u denote the lower lifted potential
trace in tesla. Its regular-image harmonic coefficient is

.. math::

   c_{nm}=\frac{n}{2n+1}\rho^{n+2}u_{nm},\qquad
   b_{{\rm image},nm}=(r/R)^{n-1}c_{nm}
       \left(nY_{nm}\widehat r+\nabla_\Omega Y_{nm}\right).

Use orthonormal real harmonics for the following bound; changing the
library's coefficient normalization does not change its physical L2
norm. The scalar and gradient addition theorems give

.. math::

   \sum_m\left|nY_{nm}\widehat r+\nabla_\Omega Y_{nm}\right|^2
   =\frac{n(2n+1)^2}{4\pi}.

Cauchy--Schwarz and :math:`r/R\le1` therefore imply the uniform bound

.. math::

   \sup_{a\le r\le R,\Omega}|\delta b_{\rm image}|
   \le \frac{\rho^2}{\sqrt{4\pi}}\|u\|_{L^2(d\Omega)}
          \left(\sum_{n>N}n^3\rho^{2n}\right)^{1/2}.

This needs square-integrable u, not a smooth lower-boundary trace.
It applies to u-dot and the magnetic rate by the same linearity.
For q=rho^2 and L=N+1 the entire infinite sum is

.. math::

   \sum_{n>N}n^3q^n=q^L\left[
      \frac{L^3}{1-q}+\frac{3L^2q}{(1-q)^2}
      +\frac{3Lq(1+q)}{(1-q)^3}
      +\frac{q(1+4q+q^2)}{(1-q)^4}\right].

At the actual radii a=6500000 m and R=9567149.797516344 m, N=1024
gives an operator-norm bound of 10^(-168.300214), multiplying the
input's physical L2 norm. Evaluate the closed form in logarithmic
coordinates; its square would underflow in float64. This excludes the lower regular-image
cutoff as a material field error for this geometry. It does not
bound the nonsmooth traces or the distinct current-image control.

Eight NumPy/JAX cases check the finite addition-theorem sum against
the actual lifted evaluator at both spheres and an interior radius,
including both poles. Harmonic normalization is measured by independent
sphere quadrature. The positive infinite-sum expression is also
checked against direct summation. No new runtime class, numerical
cutoff or physical approximation is introduced.

.. _gap-lifted-common-volume-budget:

Completed common volume controls (2026-10-11)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The remaining long runs completed normally. Remote-image degree
32/48/64, ribbon order 8/12/16 and derivative step
0.0016/0.0008/0.0004 all end at the same source-flux-order-48
evaluator. Their complete reports retain both totals and all thirty
two-sided samples. The derivative run took 7320.08 seconds; this is
a completed duration, not an estimated remaining time.

The :download:`five-control strict comparison
<../validation/mage_lifted_common_volume_controls_2026-10-11.json>`
adds sheet-surface and nearest-image quadratures. It checks identical
final signed fields, source hashes, probes, histories and frozen scales
before summing the five uncertainties. The
:download:`combined volume budget
<../validation/mage_lifted_common_volume_budget_2026-10-11.json>`
then adds independently replayed Newton-tolerance and potential-degree
controls and the source-flux ladder, retaining the measured old/new
order-32 implementation difference separately.

.. list-table:: Maximum fractions of the original frozen scales
   :header-rows: 1
   :widths: 25 35 40

   * - Equation
     - Combined diagnostic uncertainty
     - Residual plus uncertainty
   * - Faraday
     - 5.61919e-7
     - 5.99304e-7
   * - Ampere
     - 6.61976e-7
     - 6.64722e-7
   * - Magnetic divergence
     - 1.67554e-7
     - 1.69216e-7
   * - Ideality
     - 1.66491e-17
     - 1.92105e-17

All 360 measurements per equation pass the unchanged 0.0001
uncertainty and 0.001 residual-plus-uncertainty limits. The correction
is formed only after checking the two total fields. Physical-side
increments are added before assessing their cancelling residual.
The independent analytic lower regular-image bound remains separate.

The source-flux ladder includes the previously reviewed harmonic
coefficient selection and reuse of remote-image geometry. The source
hash differences are explicitly retained; no historical report is
rewritten as though it ran the new implementation. The same-order
replay difference is included in the sum, not assumed to be zero.
This is empirical equivalence and successive-refinement evidence,
not a rigorous continuum error bound or a proof of negligible mixed
control interactions. The :download:`reproduction calculation
<../validation/mage_lifted_common_volume_budget_2026-10-11.py>`
recomputes potential increments from signed delta fields and checks
their reference-file and pilot-budget hashes before combining them.

This closes the named **four-probe evaluation-control** comparison.
It does not close G3's boundary-limit and separating-interface checks,
G4's direct-source energy controls, or the finer-state/native-coverage
and ordinary-workflow gates. The full-model flag remains false.

The broad retained-equation regression run completed with 1146 passes
and ten intentional duplicate-backend skips. Its CPU refinement audits
are not redundantly rerun under JAX; portable operator contracts have
their own NumPy/JAX checks. The eight additional lower-image-bound
cases pass separately. After adding separator geometry and a southern
endpoint negative control and separate linear-contribution batching,
all 70 ribbon/convergence tests pass with NumPy and JAX in 76.19 seconds.

The new ``--separator-offsets`` diagnostic approaches the north cap,
south cap and conjugate closed segment separately, retaining both m=6
phases. It changes sampling, not the input, load, trajectory or equations.
Its low-order run is a diagnostic pilot, not an acceptance result.
The previous endpoint driver is preserved in the
:download:`pre-separator source archive
<../validation/mage_pre_separator_sources_2026-10-11.tar.gz>`.

.. _gap-native-separator-controls:

Native near-separator diagnostics (2026-10-11)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Approach the connectivity separator from all three connected regions,
not only from the northern ionosphere. Closed lines carry the northern
seed to the southern footpoint; each cap has its own ionospheric seed.
Retain both real m=6 phases, both total solutions and all thirty rate
samples, including the two sides of input knots. The history, load,
current source, potential degree and input fit remain unchanged.

The :download:`order-4 pilot
<../validation/mage_lifted_separator_Q4_2026-10-11.json>` samples
fractional flux offsets 0.01, 0.001 and 0.0001. Its largest component
mismatch is 7.19e-6 V/m. At offset 0.001 the closed-line E_phi
longitude amplitude is 8.25e-6 V/m, but increasing ribbon quadrature
substantially changes it. This deliberately coarse pilot therefore
cannot be interpreted as a physical jump.

The fixed-offset follow-up uses sixteen theta intervals and ribbon
orders 8/12/16/20, with source-flux order 48, sheet order 160 and
nearest/remote image controls 64/64. Each line is unchanged across
refinement. Maximum closed-line E_phi longitude amplitudes are:

.. list-table:: Closed-line endpoint mismatch, V/m
   :header-rows: 1
   :widths: 20 40 40

   * - Ribbon order
     - Reference total
     - Response total
   * - 8
     - 4.38937e-10
     - 4.38559e-10
   * - 12
     - 1.47751e-11
     - 1.48486e-11
   * - 16
     - 2.88985e-10
     - 2.89027e-10
   * - 20
     - 2.10941e-10
     - 2.11211e-10

The small order-12 value was not converged. Potential and zero-normal
current contributions are each about 4.18e-6 V/m and substantially
cancel. Their separately retained integrals identify which calculation
changes, without subtracting a fitted residual or changing the total
field. Potential-only linear replays at orders 8 and 12 agree with
this decomposition. At orders 16 to 20 the closed-line potential
increment is 7.54e-14 V/m, whereas the current increment is 5.01e-10 V/m.

The :download:`comparison
<../validation/mage_lifted_separator_controls_2026-10-11.json>` retains
the signed physical sides, every sample, both phases and both totals
before forming their correction. It uses the original two-degree
footprint E_phi scales, transported geometrically to cap endpoints,
as an explicitly strict additional trace diagnostic. The largest
residual plus ribbon uncertainty is 0.000622995 of that scale, below
0.001. But uncertainty alone is 0.000437070, exceeding 0.0001.
**This diagnostic fails its uncertainty requirement.** It does not
qualify either the finite-offset endpoint law or the limiting interface.
The :download:`comparison driver
<../validation/mage_lifted_separator_controls_2026-10-11.py>` verifies
common histories and field-kernel hashes; the endpoint-driver change
only retains the separate linear parts. Order 20 completed in 1365.27
seconds. No process remains running for that report.

The :download:`current-field spot check
<../validation/mage_separator_current_probes_2026-10-11.json>` refines
source-flux quadrature 32/48/64 independently of ribbon integration
and potential evaluation. It samples the same closed line near the
footpoint and at northern colatitudes 70, 85 and 89.5 degrees, mirrored
in the south. The largest field increment occurs at 85/95 degrees:
8.74e-16 then 1.41e-16 T/s, against current-field rates about 1e-12 T/s.
This localizes source-evaluation sensitivity that ribbon refinement
alone cannot settle. It is not a norm or bound on the complete ribbon.

A trial quadratic grading of the outer flux rule did not materially
improve this error and was removed. Two independent analytic boundary
trace tests also rejected that trial at their unchanged tolerances.
The original field kernel was restored byte-for-byte, verified against
the original diagnostic's SHA256. The restored-kernel ribbon,
convergence-report and selected current-field tests then completed
with 99 passes and five intentional duplicate-backend skips in 454.10
seconds. These include the two analytic boundary tests; their
tolerances were not changed. The trial's result and executed source
are preserved in the :download:`trial report
<../validation/mage_separator_graded_flux_probes_2026-10-11.json>` and
:download:`source archive
<../validation/mage_separator_graded_flux_sources_2026-10-11.tar.gz>`.
The invocation changed only the report's output filename. The original
sources, including the pre-grading field kernel, are in the
:download:`linear-rule archive
<../validation/mage_separator_linear_flux_sources_2026-10-11.tar.gz>`.
No rejected quadrature experiment remains in the model implementation.

The :download:`finer source-flux check
<../validation/mage_separator_fine_flux_probes_2026-10-11.json>` keeps
the original quadrature and refines orders 64/96/128 on the 85/89.5
degree probes and their southern mirrors. Maximum increments near
85/95 degrees decrease from 3.58e-17 to 2.25e-18 T/s. An independent
:download:`sheet-rule control
<../validation/mage_separator_fine_surface_probes_2026-10-11.json>`
doubles sheet order 160 to 320 at source orders 48 and 64; its
increments stay below 9.50e-23 T/s. The source-order-64 replay agrees
bitwise with the earlier probe report. This isolates the outer
source-flux quadrature, rather than the sheet rule, as the measured
sensitivity. It is a pointwise diagnostic, not yet a converged line
integral or a separator-limit estimate.

The :download:`probe driver
<../validation/mage_separator_current_probes_2026-10-11.py>` reproduces
the controls using ``--flux-orders``, ``--surface-order`` and
``--apex-probes-only``, with an explicit new ``--output`` path.

These CPU audits use Python 3.12.13, NumPy 2.4.3 and SciPy 1.17.1 on
arm64 macOS. The portable regression run also uses JAX/JAXlib 0.9.2.
BLAS/OpenMP thread counts are fixed to one. The
:download:`current audit sources
<../validation/mage_separator_final_audit_sources_2026-10-11.tar.gz>`
retain the endpoint driver, separate-contribution checks, comparison
drivers, original field kernel and regression tests. The strict
Sphinx 8.2.3 build and the available Ruff 0.15.12 checks pass; the
latter version is recorded rather than described as the repository's
newer pinned version.

These are diagnostic refinements of one actual dynamic history, not
new solved trajectories or altered physics. Remaining source controls,
the separator limit and the upper grazing-circle behavior must still
be qualified. Full-model acceptance remains false.

.. _gap-native-separator-split-budget:

Closed-line source and ribbon controls (2026-10-11)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The preceding diagnostic sensitivity can be reduced without changing
the simulated history or the field kernel. Reuse the potential ribbon
contribution while refining the more expensive current contribution
independently. This is the exact linear decomposition of the full
magnetic rate, including both current-potential lifts in the potential
part. It neither removes a physical contribution nor subtracts a
fitted residual. Independent batch/linearity tests verify the reuse.

The :download:`current-ribbon driver
<../validation/mage_separator_current_ribbons_2026-10-11.py>` retains
the same closed line at fractional flux offset 0.001, both real phases,
both totals and all thirty rate samples. Source orders 64/96/128 use
sheet/image controls 160/64/64. At fixed current-ribbon order 16, with
eight theta intervals, the largest reference E_phi mismatch is
4.18e-12, 2.19e-11 and 1.91e-11 V/m respectively. The smallest value
is not selected as the answer: both signed source increments remain
in the uncertainty estimate.

At source order 128, current-ribbon orders 8/10/12/16 give maximum
reference mismatches of 2.26e-10, 1.49e-10, 7.74e-11 and 1.91e-11 V/m.
The intermediate order 10 is an additional diagnostic refinement;
the final evaluator remains order 16. The original 8/12/16 comparison
is also retained and fails its uncertainty requirement. Refining the
separate potential rule to order 24 takes 42.39 seconds and changes
its closed-line contribution by at most 8.42e-13 V/m. The final
comparison therefore uses the following three controls:

.. list-table:: Common fixed-history comparison
   :header-rows: 1
   :widths: 45 25 30

   * - Control
     - Levels
     - Final setting
   * - Source-flux quadrature
     - 64 / 96 / 128
     - 128
   * - Current ribbon rule
     - 10 / 12 / 16
     - 16, eight theta intervals
   * - Potential ribbon rule
     - 16 / 20 / 24
     - 24, sixteen theta intervals

The :download:`combined result
<../validation/mage_separator_split_budget_2026-10-11.json>` passes
all 180 phase/sample/total-or-correction measurements under the same
strict sheet-scale diagnostic introduced above. The maximum E_phi
longitude amplitudes are 1.98884e-11 V/m for the reference,
1.97519e-11 V/m for the response and 4.61875e-13 V/m for their
correction. Maximum summed uncertainty is 0.0000733475 of the frozen
scale (limit 0.0001); maximum residual plus uncertainty is
0.0000898332 (limit 0.001). Uncertainties from the separate physical
contributions are added before testing their small cancelling residual.
All original scales, coarse failures and signed increments are retained.

The :download:`comparison calculation
<../validation/mage_separator_split_budget_2026-10-11.py>` verifies
identical histories, geometry, kernels and fixed boundary values. It
replaces only the archived order-20 potential integral with the newly
evaluated order-24 integral. Recalculating the uncertainty, all 180 flags
and both residual totals independently from the raw reports reproduces
the saved result. The entire source-order-128 8/12/16 ladder completed
in 1464.66 seconds; no such validation process remains running.
The :download:`executed comparison sources
<../validation/mage_separator_split_audit_sources_2026-10-11.tar.gz>`
preserve this final calculation separately from the earlier audit archive.

This is **not a full endpoint-law or interface pass**. The complete
three-component endpoint-vector mismatch remains about 5.31e-10 V/m;
its own component-wise uncertainty and scales have not been qualified
by this E_phi-only budget. The cap families, shrinking separator offset,
grazing circle, other source/image/tail controls and finer solved state
remain distinct requirements. Nor does the result qualify the remaining
energy, native-coverage or ordinary-workflow gates. The simulation's
equations, state, input, load, regularization and runtime defaults were
not changed. The ordinary curved workflow stays disabled.

.. _gap-native-separator-vector-budget:

Full closed-endpoint vector and grazing-safe components
-------------------------------------------------------

The :download:`full endpoint-vector budget
<../validation/mage_separator_vector_budget_2026-10-11.json>` reuses
the preceding current-source 64/96/128, current-ribbon 10/12/16 and
potential-ribbon 16/20/24 controls. No new field evaluation or trajectory
is substituted. Both tangential components use their **original** frozen
two-degree southern sheet scales; the radial component follows ideality
at this nongrazing endpoint. All 360 component/phase/sample/state checks
pass the unchanged 0.001 residual-plus-uncertainty and 0.0001
uncertainty-only limits.

.. list-table:: Same-history full endpoint checks
   :header-rows: 1

   * - Component
     - Maximum uncertainty / frozen scale
     - Maximum (absolute residual + uncertainty) / scale
   * - E_theta
     - 1.71446e-7
     - 5.02255e-5
   * - E_phi
     - 7.33475e-5
     - 8.98332e-5

The largest E_theta longitude amplitudes are 5.61494e-10 V/m in the
reference and 5.62970e-10 V/m in the response. A component's absolute
size alone does not determine acceptance: the meridional electric field
has a larger, independently frozen scale than E_phi. Each required,
transported and inductive contribution has parallel component below
6.1e-22 V/m. This verifies ideal assembly; ideality is imposed by the
construction and is not presented as an independent model equation test.

The comparison is reproduced with::

   python docs/validation/mage_separator_split_budget_2026-10-11.py \
     --tangential --output /tmp/separator-vector-replay.json

The :download:`executed endpoint/energy source archive
<../validation/mage_endpoint_energy_sources_2026-10-11.tar.gz>` retains
the relevant driver and kernel versions. Historical E_phi-only reports
and their source archive remain unchanged.

For the cap approach, checking just E_theta would be insufficient:
E_theta can vanish at the upper grazing circle while E_r stays finite.
The new ``check_separator_limits.py`` instead rotates the entire field
onto the orthonormal directions
``(sin(theta),-2*cos(theta),0)/sqrt(1+3*cos(theta)^2)``, e_phi and B0.
The parallel component is retained and checked, not projected away.
Frozen sheet scales are transported by the exact ribbon geometry; no
division by the endpoint B_r or new fitted scale is introduced.
Manufactured tests retain a finite normal field at exact grazing and
detect an intentionally parallel field. A separate test compares the
scale transport to the actual ribbon operator from both hemispheres,
including fractional separator offsets down to 1e-10. These tests pass
with NumPy and JAX. They validate the diagnostic, not the unfinished
native limiting-interface and energy gates.

.. _gap-native-separator-approach-budget:

Three finite separator distances: localized north-cap failure
----------------------------------------------------------------------

The :download:`all-family comparison
<../validation/mage_separator_limits_budget_2026-10-11.json>` keeps
both total histories and their difference, all thirty two-sided time
samples, both real m=6 phases and the three fractional flux offsets
0.01, 0.001 and 0.0001. The meridional component is the full ideal
vector component perpendicular to B0, not only E_theta, which vanishes
at grazing while E_r can remain finite. All component scales remain
the original frozen, geometrically transported sheet scales.

Source-flux orders 64/96/128 and potential-ribbon orders 24/32/40
complete; the current ribbon is held at order 16 on eight theta
intervals. Only these two refinement controls enter this comparison.
No state, boundary law or incoming history changes. Of 3240 checks,
3237 pass and three fail the 0.001 residual-plus-uncertainty budget.
All three failures are in the response's north-cap meridional
component at offset 0.0001, on the right side of input knots near
64830, 64870 and 64890 seconds. Equilibrium passes.

At the worst sample (64830.01536 seconds, negative real phase), the
response residual is -2.82559e-9 V/m and its measured two-control
uncertainty is 4.97312e-14 V/m. Their sum is 0.00135763 of the frozen
2.08130e-6 V/m scale. The reference has almost the same absolute
defect, -2.81875e-9 V/m, but a larger frozen scale; it passes at
0.000911173. Every difference-of-totals check passes. This cancellation
is why validation retains both totals rather than only their difference.

The very small meridional integration increments do not prove all
evaluation errors small. Current-ribbon quadrature, other kernel
controls, harmonic tails and state resolution remain separate.
Three finite offsets also do not establish a uniform interface limit.
The targeted follow-up refines the two northern longitude probes while
retaining all time samples; the historical failure is not overwritten.
The ordinary curved workflow remains disabled.

The targeted potential evaluation-cutoff replay at the closest distance
now completes at degrees 3072, 4096 and 5120, holding the potential
ribbon at order 40. Its largest northern meridional increments are
6.20e-15 and 8.45e-15 V/m, far smaller than the approximately 3e-9 V/m
endpoint defect. This control does not explain that defect. E_phi
increments are recorded separately and are not assumed negligible.
The raw :download:`degree-3072 replay
<../validation/mage_separator_closest_potential_L3072_Q40_2026-10-11.json>`
and :download:`degree-4096 replay
<../validation/mage_separator_closest_potential_L4096_Q40_2026-10-11.json>`
retain both cap families and the closed connection, all samples and
the same boundary values as the original degree-5120 run.

The :download:`same-instant knot attribution
<../validation/mage_separator_jump_attribution_2026-10-11.json>`
separates temporal continuity from endpoint consistency. It subtracts
left and right values at each identical input-knot time; it does not
estimate a time derivative. Every original and appended magnetic
coordinate is exactly continuous, as is the transported ionospheric E.
The jump of the endpoint defect is the same in the two totals to
8.90e-20 V/m, consistent with their common incoming forcing. For this
fixed-load, zero-wind experiment, the identity is

.. math::

   \Delta r_E = L_{\mathrm{ribbon}}\,\Delta\dot{b}
                 - \Delta e_{\mathrm{drive}}.

At the worst failing sample, the response's preceding left residual is
-1.89668e-10 V/m and the right residual is -2.82559e-9 V/m; the input
change adds -2.63592e-9 V/m. This localizes that part of the defect to
the instantaneous forcing response and its field evaluation, not an
accumulated time-step error or magnetic-state discontinuity. An electric
jump in time is allowed by the model. The error being tested is instead
the disagreement of two constructions of E at the same place and time.
This result does not establish convergence of the forcing response.

The endpoint driver previously accepted added ordinary upper harmonics
or the quadratic cusp, but not their combination in the saved finer
histories. It now retains both groups in their original checkpoint
ordering. Replaying the unchanged degree-192 candidate reproduces its
endpoint fields, normal rates, curls and potential-ribbon contribution
bit for bit. This is a diagnostic reader change, not a re-solve or a
change of magnetic variables. The :download:`original follow-up sources
<../validation/mage_separator_followup_original_sources_2026-10-11.tar.gz>`
preserve the code used for the preceding reports.

.. _gap-separator-state-attribution:

Targeted current integration and independent trial families
----------------------------------------------------------------------

The :download:`targeted four-control budget
<../validation/mage_separator_north_followup_budget_2026-10-11.json>`
combines source-flux 64/96/128, potential-ribbon 24/32/40,
current-ribbon 16/24/32 and potential-cutoff 3072/4096/5120 controls.
It retains both northern longitude phases at flux offset 0.0001 and
all thirty samples. The current-ribbon meridional increments are at
most 7.02e-14 and 2.59e-15 V/m, far below the endpoint discrepancy.
The meridional residual-plus-uncertainty still reaches 0.135770% of
the frozen scale. Three checks fail that budget. Ten other checks,
all azimuthal, fail the separate uncertainty-only budget. These are
not ten new physical discrepancies: the conservative contribution
uncertainty retains the larger order-16-to-24 increment.

The :download:`upper-space re-solve comparison
<../validation/mage_separator_upper_refinement_2026-10-11.json>`
uses each saved degree-192/256/384 history's actual state and rate.
It evaluates both boundary laws and both magnetic contributions.
The :download:`saved current-ribbon array
<../validation/mage_separator_upper_refinement_2026-10-11.npz>`
allows these and subsequent current histories to share one physical
integration. Applying that array after integration agrees with the
earlier integrate-after-applying-rates result to 1.44e-20 V/m.
The order-24 baseline record as read by that comparison is preserved
in :download:`its checkpoint archive
<../validation/mage_separator_upper_baseline_checkpoint_2026-10-11.tar.gz>`;
the original running record subsequently added the order-32 result.

.. list-table:: Upper-state refinement, worst response residual / frozen scale
   :header-rows: 1

   * - Upper degree
     - Meridional
     - Azimuthal
   * - 192
     - 0.135764%
     - 0.0531791%
   * - 256
     - 0.138233%
     - 0.0267934%
   * - 384
     - 0.139037%
     - 0.00940101%

These are residuals at fixed integration settings, not full uncertainty
budgets for the finer histories. They show that increasing the upper
potential space alone does not fix the meridional discrepancy.

The :download:`separate current/closed/cap re-solve comparison
<../validation/mage_separator_subspace_attribution_2026-10-11.json>`
reuses that same current map and independently evaluates all other
terms on six saved histories. Closed-potential degrees 64/96/128 and
cap-potential degrees 32/48/64 barely affect the northern meridional
residual. Current degrees 24/28/32 give worst response fractions
0.0570222%, 0.122141% and 0.135764%, respectively. This is not
convergence to zero; the coarser pass must not replace the current
candidate or justify a smaller state space. The completed studies
localize the investigation but do not yet separate all current-field
evaluation errors from current-space limitations.

The near-grazing image-quadrature controls now complete at
:download:`order 32 <../validation/mage_separator_image_Q32_2026-10-11.json>`
and :download:`order 96 <../validation/mage_separator_image_Q96_2026-10-11.json>`,
compared with the same order-64 baseline. Across the three upper-state
degrees, the maximum meridional changes are 2.26e-10 and 5.04e-14 of
the frozen scale. The azimuthal changes are 2.28e-6 and 1.01e-9.
These control increments are fractions, not percentages. The meridional
residual remains 0.135764% for the degree-192 candidate: nearest-image
quadrature is not its cause at these two northern probes. This result
does not qualify every other reconstruction control or a whole-family
uncertainty budget.

No physical boundary condition, state, input, regularization or
acceptance tolerance was changed. The ordinary curved workflow remains
disabled. The independent direct-field energy quadrature is still
unfinished; its first rule agrees with the previous harmonic energy
to 1.35 J and its rate to 0.82 W, but one rule is not a convergence
certificate.

The :download:`executed attribution sources
<../validation/mage_separator_attribution_sources_2026-10-11.tar.gz>`
include the mixed harmonic/cusp reader, subspace reader and linear-map
reuse calculations. The earlier driver versions remain in their own
archives; no historical failure report was replaced.

.. _gap-separator-forcing-response:

Instantaneous forcing separates time integration from storage errors
--------------------------------------------------------------------

At an internal held-input knot, the magnetic state is continuous.
With fixed conductances and no wind, the jump equations are

.. math::

   H\,\Delta\dot x=\Delta f,\qquad
   \Delta E_I=0,\qquad
   \Delta r_E=L_b\,\Delta\dot x-\Delta d.

Here ``Delta`` subtracts the two sides at the **same time**, not two
different times. ``L_b`` includes the zero-normal current field and
both current-potential lifts. The incoming datum d is prescribed; no
boundary equation is used to manufacture the magnetic rate. This
diagnostic isolates the instantaneous forcing response and is not a
new evolved history or a full endpoint acceptance test.

The :download:`order-40 forcing audit
<../validation/mage_separator_forcing_Q40_2026-10-11.json>` and
:download:`order-64 repeat
<../validation/mage_separator_forcing_Q64_2026-10-11.json>` retain the
nine internal knots and both northern probes at flux offset 0.0001.
The direct solve reproduces the saved rate jumps within 1.50e-15 in
the physical magnetic-energy norm. Its field replay differs from the
earlier endpoint subtraction by at most 2.86e-9 (meridional) and
7.49e-6 (azimuthal) of the original response-total scale. The latter
is recorded as an evaluation discrepancy, not hidden in a residual
correction. Potential-ribbon refinement and batching therefore remain
separate from the magnetic linear solve.

Nested current spaces use an exact QR restriction of the full energy
factor, not selected rows of the ODE generator. Degrees 16/20/24/28/32
give maximum meridional **jump-residual** percentages
0.0173201/0.0122830/0.0530588/0.114420/0.126650. These are not the
earlier full-history residual percentages. The passing coarse cases
do not demonstrate convergence or justify discarding higher modes.

The stored radial energy increments provide a separate assembly
control. They are consecutive differences P256-P128 and P512-P256;
both are subtracted to reconstruct P128. Keep the physical forcing,
current degree 32, trace spaces and field evaluation unchanged.

.. list-table:: Radial assembly control, maximum meridional jump residual
   :header-rows: 1

   * - Cubic radial panels
     - Percent of original response-total scale
   * - 128
     - 0.177837%
   * - 256
     - 0.0173926%
   * - 512
     - 0.126650%

Changing the radial integration order within the existing panels
from 4/8 to 12 changes this diagnostic by at most 1.62e-9/5.30e-11
of its scale. Changing the radial **interpolant**, in contrast, has
a material effect. The previously passing finite-area radial
observable study cannot qualify this near-separator electric trace.
Neither a small scalar energy error along a trajectory nor a tiny
algebraic solve residual bounds this particular output error.

The :download:`quintic energy comparison
<../validation/mage_separator_radial_H5_Q12_2026-10-11.json>` reuses the
same Green samples, retaining both sheet families' cross terms.
It integrates one real Fourier phase and restores the identical
other-phase block, omitting only analytically zero couplings.
The cubic increments independently reproduce the earlier assembly.
The :download:`resulting forcing check
<../validation/mage_separator_radial_forcing_Q12_2026-10-11.json>` gives
quintic P128/P256/P512 jump residuals 0.0879155/0.275272/0.923852%.
This is worse, not an improvement to adopt. Repeating energy quadrature
at orders 8 and 12 changes the meridional response by only 5.25e-11
of the frozen scale. The original Green samples and their radial
derivative consistency need checking before increasing interpolation
order or evolving-state resolution. No candidate or production
interpolator was changed.

The :download:`initial executed forcing sources
<../validation/mage_separator_forcing_initial_sources_2026-10-11.tar.gz>`
preserve the driver before adding the optional energy-increment input.
The direct-current energy run has completed its first two angular
rules, 24/32 at radial order 8. Their maximum differences are 2.85 J
and 0.54 W. Three rules remain; this is still not a completed energy
convergence certificate.

.. _gap-panel-green-assembly:

Panel-accumulated Green integrals improve the dynamic separator trace
---------------------------------------------------------------------

The :download:`direct sample check
<../validation/mage_separator_green_samples_2026-10-11.json>` contracts
the nine actual forcing jumps before integrating their original
force-free currents. At the same four stored radii, order 64 reproduces
the old table to roundoff. This rules out a mismatched table/source
implementation for this check. Orders 96 and 128 instead change the
rate fields by approximately 6.7e-6 of their fixed angular-RMS scales.
That sample error must not be confused with interpolation error or with
the much smaller solve residual. The :download:`executed direct sources
<../validation/mage_separator_green_sample_sources_2026-10-11.tar.gz>`
retain the evaluator used before the panel implementation was added.

``poloidal_green_table`` now provides a separately tested way to prepare
the same zero-normal field. Each radial panel samples the original
current once. Accumulate the inward and outward Green integrals using
bounded radius-ratio powers, then apply the same two harmonic images.
Known logarithmic source terms retain their analytic quadrature moments.
No radial state, finite-difference evolution, fitted curl, regularization,
or physical term is introduced. The direct whole-branch evaluator is
retained as an independent check. Quadrature order is explicitly **per
panel**, not the old whole-branch order.

Independent manufactured fluxes, including a degree-512 endpoint
logarithm, pass with NumPy and JAX. A source-call check confirms exactly
one sample set per panel. For 128 panels and order 8, this is 1024
source radii, versus 16384 for the old order-64 table construction.
This is a source-evaluation count, not a measured sixteen-fold wall-time
speedup. Compact native tables retain explicit harmonic/current indices;
analytically zero Fourier couplings need no storage.

The :download:`native table review
<../validation/mage_panel_green_review_2026-10-11.json>` separates
128-panel orders 8/12 from 128/256-panel order-8 refinement. Their
field increments are at most 5.46e-12 and 5.47e-12 of the original
angular-RMS scales at the four common radii. The finest panel result
agrees with direct order 128 to 1.53e-9; direct orders 96 and 128 differ
by as much as 3.83e-7 in this retained phase. This checks actual
forcing-direction fields, not every possible current or the whole model.

Reintegrate the complete current-energy change, including both
unchanged sheet families' cross terms, and re-solve both total loads.
Keep the physical boundary work and incoming drive fixed. The new
Cholesky factor only changes numerical coordinates; the two initial
physical equilibria agree with their originals within 5.34e-15 in
magnetic-energy norm. The :download:`full-history comparison
<../validation/mage_separator_panel_history_review_2026-10-11.json>`
then evaluates both boundary laws and both magnetic contributions on
each history's own state and rate.

.. list-table:: Re-solved northern traces, maximum response residual / frozen scale
   :header-rows: 1

   * - Radial panels, quintic interpolation
     - Meridional
     - Azimuthal
     - Raw component checks exceeding 0.1%
   * - 64
     - 0.248333%
     - 0.0666799%
     - 11
   * - 128
     - 0.0257460%
     - 0.0571222%
     - 0
   * - 256
     - 0.00732383%
     - 0.0560815%
     - 0

The count includes both totals and their difference, both components,
both northern longitude phases and all thirty samples: 360 raw checks
per history. The original candidate's corresponding meridional maximum
was 0.135764%. This is genuine dynamic re-solve convergence at the tested
probes, not a subtraction fitted to the old residual. It supports a
numerical assembly explanation; it does not prove continuum existence.
The azimuthal component does not share the same rate of improvement.

These raw results are **not** a new release pass. Complete evaluation
uncertainties on the changed histories, all separator families,
interface/volume and energy/work checks, further independent spatial
refinement and other native loads/sectors remain required. No older
history's pass is automatically transferred. The production curved
workflow stays disabled, and the physical slow-evolution qualification
is unchanged. The :download:`executed panel and history sources
<../validation/mage_panel_green_executed_sources_2026-10-11.tar.gz>`
preserve the new assembly and all three re-solves.

.. _gap-improved-history-validation:

Validation follows the improved trajectory, not the old checkpoint
------------------------------------------------------------------

The named target is ``mage_panel_green_P256_history_2026-10-11.npz``.
The :download:`review driver
<../validation/mage_panel_green_validation_2026-10-11.py>` checks this
history's source hash and clock in each new report. Rerun it as the
audits finish; its :download:`snapshot
<../validation/mage_panel_green_validation_2026-10-11.json>` distinguishes
completed measurements from incomplete calculations and missing gates.
The earlier direct-energy run cannot qualify this trajectory merely by
finishing. Its source version is preserved separately.

The source-layer image maps at orders 32/64/96 are genuinely reusable:
their current coordinates and endpoint geometry are unchanged. Applying
each map to the new rate gives a largest meridional increment of
2.25e-10 and azimuthal increment of 2.28e-6 of the original frozen
scales. These are new trajectory-specific measurements, not transferred
old error estimates. The potential-ribbon ladder at orders 24/40/64
is insufficient in the azimuthal component, despite its small
meridional uncertainty. It remains in the record; finer rules are a
separate control, not a change of the accepted tolerance or ODE.
The subsequent 64/96/128 ladder still exceeds the uncertainty-only
limit. The 96/128/192 ladder, combined with the image control on the
same improved rates, passes all 360 northern checks for these **two
named controls**. Maximum residual plus estimated uncertainty is
0.007325% meridionally and 0.056605% azimuthally; maximum combined
uncertainty is 0.006028%, below its unchanged 0.01% limit. The limit
on residual plus uncertainty remains 0.1%. Current-ribbon, source,
sheet and field-tail errors have not been counted as zero; they still
need independent qualification before the complete boundary gate.

Normal Faraday at the separator probes needs a **local** derivative.
At flux offset 0.0001, the lower probe is about 7.28e-5 rad from a
footprint. The eighth-order centered stencil at step 5e-5 rad extends
2e-4 rad in either direction and crosses that interface. Its roughly
3.66e-12 T/s result is therefore not an admissible pointwise residual.
The :download:`new one-sided-region evaluation
<../validation/mage_panel_green_P256_separator_normal_steps_2026-10-11.json>`
uses centered stencils wholly within their respective regions, at
steps 8e-6, 4e-6 and 2e-6 rad. Their maxima remain about 3.89e-15 T/s.
No field smoothing or one-sided physical boundary law is introduced.
The geometric clearance and the actual stencil width are now reported
explicitly; an independent test checks the endpoints of the stencil.
This correction concerns surface derivatives only, not the previous
magnetic ribbon integrals. The nonzero analytic electric footprint jump
still needs its own interface qualification.

Independent energy/work and volume calculations use the improved
states and rates on both total solutions and every input-knot side.
The current-ribbon experiment includes both caps and the closed
connection. Completion of any one calculation is not completion of
its error budget or the model. The reusable direct-energy driver now
takes an explicit history and upper extension and saves each full
current-energy matrix; the ribbon driver likewise saves its geometric
maps. Future histories need only a matrix application for unchanged
geometry. A manufactured energy identity checks this reuse for
independent states and rates with both NumPy and JAX.

The :download:`executed audit sources
<../validation/mage_panel_green_active_audit_sources_2026-10-11.tar.gz>`
retain the versions used to start the new calculations, before the
surface-stencil reporting change. No production workflow is enabled.

The four completed P256 audits and their actual scope
----------------------------------------------------------

The :download:`energy/work integrals
<../validation/mage_panel_green_P256_work_2026-10-11.json>` now complete
all three boundary rules, five potential rules and seven current-field
rules. The review combines six three-level controls, measuring each
physical power term before cancellation. All 90 sample/state checks
pass; the largest residual plus estimated uncertainty is 2.42737e-10
of the frozen pilot scale. This is a finite-field result. The raw
roundoff-sized balance is not an independent proof of the magnetic
representation used by the evolution. Source/Green/projection controls,
direct-layer energy and current/potential orthogonality remain separate.
Manufactured regression tests deliberately cancel independent power
errors and verify that their uncertainty still fails the budget.

The :download:`volume derivative audit
<../validation/mage_panel_green_P256_volume_Q16_2026-10-11.json>` completes
steps 0.0016/0.0008/0.0004 on all four fixed probes and thirty samples.
All 360 comparisons of each of Faraday, Ampere, magnetic divergence
and ideality pass this measured control. Their worst residual plus
derivative uncertainty, as fractions of the original scales, is
7.293e-8, 6.636e-7, 1.634e-7 and 3.361e-18 respectively. These are not
the older trajectory's full eight-control volume budget.

The :download:`finite-area normal-Faraday audit
<../validation/mage_panel_green_P256_lower_flux_2026-10-11.json>` completes
all eighteen combinations. Its 720 checks at 2-degree and 5-degree
half-widths pass electric orders 64/128/256 and normal degrees
2048/4096/5120. Worst residual plus measured uncertainty is
8.582e-7 and 9.172e-6 of the frozen scales, respectively. Errors in
both physical sides are counted before cancellation.

The :download:`all-family current ribbons
<../validation/mage_panel_green_P256_current_Q24_Q32_2026-10-11.json>`
complete orders 24 and 32 at source order 128. Combined with the
potential order-192 evaluation, their raw endpoint residuals remain
small on the north cap, south cap and closed connection at fractional
flux offset 0.0001. Two current-ribbon levels are not a complete
three-level uncertainty control. The third ribbon rule (16) and the
source ladder (64/96/128 at ribbon order 32) are now being computed
on this same trajectory. Full geometric maps are saved for reuse;
the image/surface and limiting-interface requirements remain explicit.

The old direct-source energy calculation completed all five rules,
but concerns the older history. The new P256 direct-source run uses
angular orders 24/32/40 and radial orders 4/6/8 on two panels and now
saves the complete current-energy matrices. It is not marked passed
before those integrals and the separate controls finish.

The interface and new state-space re-solves
------------------------------------------------

The :download:`independent one-sided electric fields
<../validation/mage_panel_green_P256_interface_2026-10-11.json>` approach
the analytic nonzero footprint jump. Source orders 64/128/256 keep
the field-side uncertainty below 1.42e-17 V/m. At angular offset
1e-10 rad, the largest difference from the analytic jump is
2.39e-13 V/m. The exact single-sector longitude amplitudes are
3.756e-12 V/m for the reference and 2.638e-12 V/m for the response.
No jump is subtracted from a field or from a Faraday residual.
These are approach-to-trace diagnostics, not a physical sheet width.

The P256 system was re-exported with its explicit energy-coordinate
convention, and every numerical array was checked bitwise against the
original history. Only metadata differs. The :download:`joint
Galerkin re-solves
<../validation/mage_panel_green_P256_joint_subspaces_2026-10-11.json>`
then use 672/888/1104 coordinates, ending at that exact parent state.
The parent-rate replay agrees within 8.15e-13 of its energy-norm
scale. Worst reference footprint jumps are 4.40732e-11, 1.18539e-11
and 3.75520e-12 V/m; response maxima are 2.53315e-11, 6.54760e-12
and 2.63751e-12 V/m. This is genuine re-solved spatial refinement,
not improving a diagnostic quadrature on a fixed field. It supports
a discretization explanation but proves neither a zero limiting jump
nor the southern interior/grazing limit.

The same new re-solves also complete the :download:`four sheet-field
observers <../validation/mage_panel_green_P256_joint_observables_2026-10-11.json>`
and the :download:`radial magnetic observer
<../validation/mage_panel_green_P256_joint_Br_2026-10-11.json>`.
All five fields pass both successive-increment budgets at the original
2-degree and 5-degree windows, phases, times and total/correction scales.
Worst increment plus observer uncertainty is 0.228898%, below 0.25%.
The Br observer uses projection orders 4096/6144/8192, normal degrees
4096/4608/5120 and observer orders 64/96/128; its largest estimated
uncertainty is 0.000557%, below the separate 0.01% allowance.
The review recomputes every pass from the saved signed observations
and side-wise uncertainties, rather than trusting summary flags.
These are nested-parent results, not a separately finer parent or
all-sector convergence. Those requirements remain outstanding.

The :download:`executed consolidation sources
<../validation/mage_consolidation_executed_sources_2026-10-11.tar.gz>`
preserve the exact interface and system-export versions used here.
The :download:`previous driver versions
<../validation/mage_pre_consolidation_sources_2026-10-11.tar.gz>` are
also retained. The physics, prepared forcing, steady initial states,
acceptance scales and ordinary workflow restriction are unchanged.

.. _gap-p256-restart:

P256 restart and independent refinement follow-up (2026-10-11)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :download:`P256 restart report
<../validation/mage_panel_green_P256_restart_2026-10-11.json>` repeats
the five enriched restart checks on the improved system itself, not its
predecessor. Checkpoints at saved time indices 1, 2, 9, 10 and 19 include
input knots and interior times. Both total loads and their correction
pass the unchanged 1e-10 relative replay tolerance in the magnetic-energy
norm: the largest state fraction is 9.565e-16 and the largest rate
fraction is 9.020e-13. The state scale is the peak norm of the uninterrupted
history; the rate scale is its peak rate norm. These are replay diagnostics,
not the frozen dimensional scales for physical field observations.

Checkpoint states, input times, forcing, energy factor and both generators
are saved and reloaded exactly. A restart at a knot uses its right-hand
forcing; subsequent comparisons retain every left/right limit and the
last interval's left rate. Repeated samples of the magnetic state at a
knot are identical. With the same fixed linear magnetic reconstruction
this also preserves sheet-current continuity; it does not force E or
the rate to be continuous across an input update. No state coordinate,
including either quadratic cusp, is omitted.

The restart driver now takes an explicit system and output path. It does
not reconstruct an old system by default. Reproduce this audit with::

   python docs/validation/mage_lifted_restart_2026-10-09.py \
     docs/validation/mage_panel_green_P256_system_2026-10-11.npz \
     --output docs/validation/mage_panel_green_P256_restart_2026-10-11.json

Choose a fresh output path when the recorded result already exists.
The :download:`executed restart/review sources and regression tests
<../validation/mage_pilot_completion_executed_sources_2026-10-11.tar.gz>`
preserve the versions used for this check.
The :download:`earlier driver/source snapshot
<../validation/mage_before_pilot_completion_sources_2026-10-11.tar.gz>`
preserves the previous hard-coded driver and the numerical sources used
by the current ribbon and coordinate-refinement runs. The new small
restart tests use independent affine matrix exponentials. They detect
both a substituted incoming rate at an input knot and a discontinuity
in an extra magnetic coordinate. The focused NumPy/JAX test selection
passes 118 tests. CPU diagnostic tests remain explicitly NumPy-only.

This completes the five **state/rate replay** checks, not the
physical-observer restart budget or the ordinary curved Simulation
workflow. The :download:`same-history review
<../validation/mage_panel_green_validation_2026-10-11.json>` keeps that
qualification and verifies the exact source-system hash.

Two further fixed-contract calculations were started alongside this audit:

* Northern endpoint current ribbons at order 48 and source orders
  64, 96 and 128, at the original two phases and fractional flux offset
  0.0001. The new budget uses ribbon orders 24/32/48 and all source
  controls at the same order-48 anchor. Potential orders 96/128/192
  and the original scales remain fixed. The older seven uncertainty
  failures are preserved; no pass is inferred until all new controls
  finish and their uncertainties are combined.
* Separate current, closed-potential, cap-potential and upper-coordinate
  re-solves of the P256 system. The current ladder is 24/28/32; closed
  is 64/96/128; cap is 32/48/64; upper is 128/160/192. Each holds the
  other three families at 32/128/64/192. The existing sheet and Br
  observers retain their quadratures, fixed measurement locations,
  original scales and acceptance thresholds. This is not the required
  separately combined finer parent.

The review records unfinished families explicitly, and independently
recomputes each finished observer budget from its saved arrays. Neither
the equations nor the candidate history changed during these checks.

.. _gap-p256-refined-endpoints:

Completed northern refinement (2026-10-11)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

All three northern source rules at current-ribbon order 48 have now
finished. The :download:`same-history review
<../validation/mage_panel_green_validation_2026-10-11.json>` combines
current-ribbon orders 24/32/48, source orders 64/96/128 at the common
order-48 anchor, and potential-ribbon orders 96/128/192. Each uncertainty
is the larger of its two successive increments; the three uncertainties
are added, not cancelled. The two original northern phase probes, all
thirty rate samples, both total solutions and their difference are retained.

**All 360 northern measurements pass these three controls.** The maximum
combined uncertainty is 0.00726225%, below the unchanged 0.01% allowance;
the maximum residual plus uncertainty is 0.0594015%, below 0.1%.
The seven failures in the earlier 1073/1080 budget are therefore resolved
by diagnostic integration refinement, without changing the state history,
equations, input, normalization or acceptance thresholds. The older failed
budget is preserved. The earlier southern and closed-family checks passed;
source/image and interface controls still prevent claiming complete P2.

The separate current-coordinate re-solves at 24/28/32 also pass all five
finite-area fields at both window widths. The largest increment plus
observer uncertainty is 0.0799241% for the sheet fields and 0.00117473%
for Br, both below 0.25%. The separate closed-potential re-solves at
64/96/128 now pass all five fields too: their corresponding maxima are
0.0612747% and 0.00111355%. Cap and upper coordinate refinements are still
running; neither those nor the combined finer parent are inferred from
the completed families.

The :download:`updated review source and checklist snapshot
<../validation/mage_pilot_completion_review_sources_2026-10-11.tar.gz>`
preserves the aggregation used for these results. A state-family review
is explicitly incomplete until both its sheet and Br observers finish.

.. _gap-p256-upper-audit:

Diagnosing the repeated polar Br sensitivity (2026-10-11)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The completed P256 independent upper ladder, 128/160/192, fails 83
of its 32760 two-degree Br increment comparisons. They are confined
to the sine phase at colatitudes 2, 4 and 178 degrees, in the total
reference or response. The correction and the five-degree observations
pass. The maximum increment plus uncertainty is 0.507525%, against
0.25%. This is the same coarse-space sensitivity recorded in
:ref:`gap-lifted-independent-refinement`, not a newly discovered
equation failure. The earlier finer-space pass could not, however,
be transferred to the changed P256 dynamic history.

The :download:`independent polar audit
<../validation/mage_upper_Br_high_precision_audit_2026-10-11.json>`
and :download:`reproduction script
<../validation/mage_upper_Br_audit_2026-10-11.py>` separate three issues:

* The discrepancy is already present in the initial equilibria. It is
  a difference between spatial approximations, not a temporal magnetic
  jump or an input-knot rate convention.
* Direct SciPy associated-Legendre evaluation with explicitly normalized
  C2 latitude windows reproduces the saved averages to 5.73e-25 T.
  Forming the complete physical linear observation row before applying
  the histories agrees to 1.12e-24 T. Neither the latitude averaging
  nor subtraction of the saved histories explains the failure.
* Residual corrections using 50-digit decimal dot products change
  the polar averages by at most 1.36e-22 T across the six tested
  equilibria. The initial worst-case difference is 4.53e-17 T.
  This checks solution arithmetic for the fixed assembled matrices,
  not the independent accuracy of their quadrature. The first audit's
  ``longdouble`` was only float64 on this host; the reported higher
  precision check uses explicit decimal arithmetic instead.

The physical observation is

.. math::

   q_I = D_{uu}(\widetilde u+p_I j)
         +D_{uv}(\widetilde v+p_M j),
   \qquad
   D_{uu,\ell}=\frac{\ell}{2\ell+1}
       \left[\ell+1+\ell(a/R)^{2\ell+1}\right],
   \quad D_{uv,\ell}=-\ell(a/R)^{\ell-1}.

These are the existing magnetic-potential maps, not a replacement
boundary equation. At the northern two-degree sine-phase response
measurement, the initial 160-to-192 difference separates as follows:

.. list-table:: Signed contributions to the Br change
   :header-rows: 1
   :widths: 65 35

   * - Contribution
     - Change (T)
   * - Lower magnetic potential
     - -4.39103e-17
   * - Current-potential lifts at both boundaries
     - -1.41051e-18
   * - Upper magnetic potential directly continued downward
     - +1.85676e-25
   * - Upper quadratic cusp directly continued downward
     - +4.07729e-49

About 97% comes from the lower potential adjusting to the coarser
upper solution, not direct downward penetration of its added high
harmonics. The measured polar m=6 field and its frozen scale are
small; the scale at this response measurement is 8.94828e-15 T.
That explains sensitivity of a relative test, but does not justify
changing the scale, omitting the poles or relaxing its threshold.

The :download:`new finer-history driver
<../validation/mage_upper_Br_refinement_2026-10-11.py>` applies the
same P256 current-energy increment to the archived 192/256/384
systems, retaining all boundary work, drive and cusp/harmonic cross
terms. It re-solves both complete histories from their own equilibria
on the unchanged native clock; it does not copy their previous states.
The :download:`new history report
<../validation/mage_panel_green_P256_upper_finer_histories_2026-10-11.json>`
confirms that the degree-192 energy factor is bitwise identical to the
current candidate. Maximum state/rate replay fractions are 1.62e-16
and 6.73e-14 in the fixed magnetic-energy norm. The finer histories
have 1232 and 1488 evolving coordinates. The candidate remains at
1104; no production model, physical equation or input was changed.

**The updated finer study passes all five fields.** The
:download:`magnetic report
<../validation/mage_panel_green_P256_upper_finer_Br_2026-10-11.json>`
and :download:`sheet-field report
<../validation/mage_panel_green_P256_upper_finer_observables_2026-10-11.json>`
retain both real phases, both totals and their correction, every
original window and all thirty native rate samples. Both successive
increments pass 0.25%; the degree-192 to degree-384 comparison passes
0.5%. Estimated observer uncertainty is included on both sides.

.. list-table:: P256 upper-space comparison, fractions of frozen scales
   :header-rows: 1
   :widths: 26 18 28 28

   * - Fields
     - Half-width
     - Largest successive increment plus uncertainty
     - 192 to 384 change plus uncertainty
   * - Br
     - 2 degrees
     - 0.00118352%
     - 0.00119487%
   * - Br
     - 5 degrees
     - 0.000004982%
     - 0.000005795%
   * - K_theta, K_phi, E_theta, E_phi
     - 2 degrees
     - 0.000067915%
     - 0.000119987%
   * - K_theta, K_phi, E_theta, E_phi
     - 5 degrees
     - 0.000030587%
     - 0.000054468%

Maximum Br observer uncertainty is 0.00055654%, below 0.01%.
The new :download:`same-candidate review
<../validation/mage_panel_green_validation_2026-10-11.json>` recomputes
the budgets from signed arrays and checks replay against the current
candidate's observed fields, not merely its energy norm. It keeps the
83 coarse failures as a separate result. An independent application
of the physical observation rows to the finer histories also recovers
the small polar changes, retaining the added harmonics' direct fields.

The observed failure was coarse upper-space sensitivity, amplified
by small polar m=6 field scales. No measurement bug or time-integration
defect was identified here. Finer diagnostic quadrature alone would
not have repaired that 160-to-192 comparison. The 192-to-256-to-384
study supplies the missing evidence that the retained candidate is
stable against further **upper-only** refinement. The separately
combined finer parent, common reconstruction/interface budgets and
independent energy check still remain; this is not full validation.

The :download:`executed investigation sources
<../validation/mage_upper_Br_investigation_sources_2026-10-11.tar.gz>`
preserve the drivers, shared observer code and review. The initial
working-precision audit is retained in a :download:`separate archive
<../validation/mage_upper_Br_initial_audit_sources_2026-10-11.tar.gz>`;
its arithmetic check is superseded by the explicit 50-digit one above.

.. _gap-p256-restart-fields:

Physical-field restart (2026-10-11)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :download:`physical restart report
<../validation/mage_panel_green_P256_restart_fields_2026-10-11.json>`
closes P6 for the unchanged P256 candidate. The :download:`driver
<../validation/mage_restart_fields_2026-10-11.py>` reconstructs all five
Br/K/E measurements from the persisted restart differences, retaining
both real phases, both total loads, their correction and every subsequent
native sample. Applying the physical linear observers to coefficient
differences avoids subtracting nearly equal fields; it is not a
replacement by a coefficient or energy norm.

All 251160 two-degree and 240120 five-degree comparisons pass the fixed
0.001 restart-fraction budget. The largest difference plus estimated
observer uncertainty is 1.29126e-11 of its original physical scale.
The separate observer controls use sheet quadratures 32/48/64, magnetic
projection orders 4096/6144/8192, cutoffs 2048/4096/5120 and window
quadratures 64/96/128. The largest uncertainty fraction is 6.724e-17,
below 0.0001. This qualifies replay, not the absolute accuracy of the
candidate's fields. The saved signed differences, masks, frozen scales
and pass arrays are in the :download:`measurement archive
<../validation/mage_panel_green_P256_restart_fields_2026-10-11.npz>`.

.. _gap-p256-combined-refinement:

Combined refinement of all four coordinate families (2026-10-11)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The combined comparison was assembled at current degree 36,
closed/cap degrees 160/80 and upper degree 256, retaining the original
degree-192 singular profiles and both quadratic cusps. This means 1384
evolving coordinates rather than 1104. The old physical coordinates,
their energy/work/drive block and their mutual couplings are retained;
every coupling to an added coordinate is assembled from the same
magnetic energy and boundary laws. Both complete histories were then
re-solved from their own equilibria on the unchanged input clock.
The :download:`history report
<../validation/mage_panel_green_P256_combined_histories_2026-10-11.json>`
records the assembly and coordinate checks; the :download:`driver
<../validation/mage_combined_space_2026-10-11.py>` retains the governing
magnetic-energy and boundary-work operations explicitly.

The reassembled old-coordinate energy differs by 3.75e-8 in normalized
Frobenius norm. Boundary work and drive agree to 3.45e-14 or better.
The old lower-gradient columns are bitwise identical; current-field
columns agree within 4.55e-15 of their individual sampled peak.
The saved old-coordinate blocks are retained exactly, with all new
cross terms. No eigenvalue shift, truncation or extra physical damping
was introduced. The extra upper-gradient evaluation computes only its
selected harmonic columns; this agrees bitwise with evaluating and
then slicing the full basis on the independent test grid.

The completed :download:`current/electric-field comparison
<../validation/mage_panel_green_P256_combined_observables_2026-10-11.json>`
has maximum changes plus uncertainty of 0.089363% and 0.041090%
for the two-degree and five-degree windows. Both pass the fixed 0.5%
combined-refinement allowance. The embedded candidate reproduces its
previous K/E measurements bitwise. The largest analytic footprint
jump decreases from 3.756e-12 to 1.830e-12 V/m; this supports refinement
of that defect, not complete separator or grazing acceptance.

The initial :download:`coarse Br diagnostic
<../validation/mage_panel_green_P256_combined_Br_coarse_2026-10-11.json>`
is preserved as a failure of its uncertainty allowance. It inadvertently
used the script's default cutoffs 2048/4096/5120 instead of the candidate's
established 4096/4608/5120 ladder. The coarse cutoff increment contributes
0.05018% uncertainty against 0.01%, in the same small polar measurements
of both histories. The candidate's finest Br values reproduce bitwise;
there is no changed baseline or evidence here for an evolution defect.
The corrected diagnostic uses the existing finer ladder, without changing
either history or an acceptance threshold.

**P5 now passes for the frozen candidate.** The completed
:download:`Br measurement report
<../validation/mage_panel_green_P256_combined_Br_2026-10-11.json>`
gives maximum change plus uncertainty 0.0011780% (two-degree windows)
and 0.000005341% (five-degree windows). Its maximum independent observer
uncertainty is 0.00055654%, below 0.01%. All 160200 combined Br/K/E
comparisons pass. Together with the already qualified separate-family
and joint ladders, this closes the declared solution-convergence item.
It does not replace the remaining candidate equation, interface or
independent-energy controls, and does not enable ordinary curved
Simulation. The candidate remains the original 1104-coordinate history.

Reproduction uses the repository's numerical environment and the archived
upstream geometry and candidate, from the repository root::

   export PYTHONPATH=.:src:../kompe/src
   export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
   python docs/validation/mage_panel_green_table_2026-10-11.py \
     --panels 256 --quadrature-order 8 --current-degree 36 --degree 512 \
     --output docs/validation/mage_combined_current36_P256_table_2026-10-11.json
   python docs/validation/mage_combined_space_2026-10-11.py boundary \
     --output docs/validation/mage_combined_current36_boundary_2026-10-11.json
   python docs/validation/mage_combined_space_2026-10-11.py energy \
     --output docs/validation/mage_combined_current36_energy_2026-10-11.json
   python docs/validation/mage_combined_space_2026-10-11.py system \
     --output docs/validation/mage_panel_green_P256_combined_histories_2026-10-11.json
   python scripts/tools/check_lifted_observables.py \
     docs/validation/mage_panel_green_P256_combined_histories_2026-10-11.npz \
     --output docs/validation/mage_panel_green_P256_combined_observables_2026-10-11.json
   python scripts/tools/check_lifted_magnetic_observables.py \
     docs/validation/mage_panel_green_P256_combined_histories_2026-10-11.npz \
     --normal-degrees 4096 4608 5120 \
     --output docs/validation/mage_panel_green_P256_combined_Br_2026-10-11.json

The remaining volume-control batch uses the exact archived endpoint
driver from the completed candidate audit. Its live replacement added
surface-stencil clearance reporting, not a volume-equation change.
The derived reference records relocation of that hash-identical archived
source and retains every numerical row unchanged. This preserves exact
source provenance without waiving the comparison guard or rerunning a
previous trajectory. The original report is not overwritten.

The :download:`completed-refinement source snapshot
<../validation/mage_completed_refinements_sources_2026-10-11.tar.gz>`
contains the working PynaMIT/Kompe sources, tests, diagnostic drivers
and exact archived versions used by the earlier geometry stages.
It does not claim that the still-running volume and energy controls
have passed. The checkout bases were PynaMIT
``1abf305f6a860c33bcd120cc0858d77c36a20323`` and Kompe
``6bf59356cd3f88593759a37ef18e7ed8c04beb01``; the snapshot, not those
commits alone, includes the uncommitted implementation under test.

The local environment was Python 3.12.13, NumPy 2.4.3, SciPy 1.17.1,
JAX/jaxlib 0.9.2, SymPy 1.14.0, pytest 9.0.3, Sphinx 8.2.3 and
Ruff 0.15.12 on macOS arm64. The focused workflow tests passed
31 cases on each backend; selected symbolic, radial-induction,
reference-correction, residual-work and dynamic-normal-cusp tests
passed 171 cases across both backends. Numerical validation here is
an explicit CPU diagnostic, with one BLAS thread per process.

.. _gap-p256-grazing-limit:

Total driven field at upper grazing (2026-10-11)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :download:`grazing-limit audit
<../validation/mage_panel_green_P256_grazing_limit_2026-10-11.json>`
closes the upper-boundary trace part of P3 on the unchanged candidate.
It does **not** close the interior separator or the southern closed-line
endpoint requirement. The :download:`driver
<../validation/mage_grazing_limit_2026-10-11.py>` checks all thirty
samples, both loads and their difference, both longitude phases and
both one-sided limits. Source quadratures are 64/128/256.

Write mu=cos(theta), and let s=+1/-1 denote the northern/southern
approach to the upper equator. For the prescribed fitted voltage Phi,
dPhi/dmu=0 at mu=0. The total affine law and ideality give the limits

.. math::

   E_r^{(s)}(0)
     =-v_{A,0}s\bigl(b_\phi^{(s)}(0)-b_{{\rm ref},\phi}(0)\bigr)
       -{\Phi_{\mu\mu}(0)\over 2R},
   \qquad E_\theta^{(s)}(0)=0,

   E_\phi^{(s)}(0)
     =-v_{A,0}\bigl(b_\theta(0)-b_{{\rm ref},\theta}(0)\bigr)
       -{\Phi_\phi(0)\over R}.

The voltage-curvature term is essential: imposing ideality only on the
homogeneous impedance would omit it. The native voltage's equatorial
theta field is below 4.67e-20 V/m, consistent with its recorded fitting
constraint. The associated-Legendre equation supplies the independent
curvature formula Y_mumu=(m^2-l(l+1))*Y at the equator. The terminating
sheet has B_phi limits +/-a/R times its Fourier amplitude; its B_theta
limit is continuous. The regular volume-current and upper-potential
traces are also continuous there. Consequently E_phi has a common
limit, whereas E_r may have two distinct finite limits. At this circle
E_r is normal to the separating surface; its jump is not a forbidden
tangential electric jump.

The direct finite-distance evaluator includes the full imposed drive
before applying ideality. No field component is clamped, no small
normal-field floor is used, and the equatorial tan(theta) expression
is not evaluated at its singular point. The analytic limit is compared
with that independent evaluator, retaining the earlier approach points
and then offsets 1e-8, 3e-9 and 1e-9 radians. Load and drive increments
are counted separately before cancellation, as are field-quadrature
and distance-to-limit uncertainties.

All **720 comparisons pass** the unchanged 0.1% residual-plus-uncertainty
and 0.01% uncertainty-only budgets. Their maxima are 0.00261082% and
0.00261065%, respectively, using the original geometrically transported
footprint scales. The earlier :download:`coarser limit audit
<../validation/mage_panel_green_P256_grazing_limit_coarse_2026-10-11.json>`
is preserved: offsets 1e-7, 3e-8 and 1e-8 leave an uncertainty of
0.026107%, so only 555 of its 720 checks pass. Its source is retained
in the :download:`initial source snapshot
<../validation/mage_grazing_initial_sources_2026-10-11.tar.gz>`.
Neither this refinement nor the analytic limit changes the history,
the magnetic/electric laws or an acceptance threshold.

The manufactured voltage sin(theta)^m*(A+D*cos(theta)^2)*cos(m*phi)
independently checks the curvature sign and finite normal field, with
both magnetic polarities and with/without the Boris load correction.
The impedance and distributional-curl test files pass all 64 cases
across NumPy and JAX. This is an additional boundary check, not evidence
that a finite sampling test proves general continuum reconstruction.

Reproduce the final limit comparison with the numerical environment
and PYTHONPATH stated above::

   python docs/validation/mage_grazing_limit_2026-10-11.py \
     --final-offsets 1e-8 3e-9 1e-9 \
     --output /tmp/p256-grazing-limit.json

.. _gap-p256-whole-sphere:

Same-candidate whole-sphere Faraday bands (2026-10-12)
-------------------------------------------------------------------------------

The earlier whole-sphere report evaluated an older history and used
descriptive scales from that history. It did not close this part of P2
for P256. The :download:`new audit
<../validation/mage_panel_green_P256_surface_modes_2026-10-11.json>`
evaluates the unchanged P256 states and rates at all thirty samples,
including the two sides of held-input knots. It retains both real m=6
phases, both total solutions and their difference.

The two physical sides are obtained separately. Projecting the actual
regional potential rate and adding its harmonic image/current-lift terms
gives the normal magnetic rate. Integration by parts of the sheet electric
field gives its weak curl, including jump sources. Neither side is
obtained by finite differencing the history or by reading the evolution
matrix's tested equation. Latitude quadratures 4096, 6144 and 8192 retain
every harmonic from degree 6 through 3072. For each side, the larger of
the two final increments contributes to the diagnostic uncertainty;
the two side uncertainties are added before acceptance.

The separate :download:`sheet-current source control
<../validation/mage_panel_green_P256_surface_source_2026-10-12.json>`
refines the toroidal-current Green integration at orders 64, 128 and
256, retaining the finest latitude rule. Only the volume-current term
changes under this control. The fixed regional gradient and analytic
sheet fields cancel from its increments by linearity of the resistance
law and weak curl. Signed current contributions are retained in the NPZ;
no residual is fitted, subtracted or used to modify the history. This
source uncertainty is added to, not substituted for, quadrature error.
Its maximum is 5.71e-10 of the frozen scale.

The :download:`scale record
<../validation/mage_frozen_surface_scales_2026-10-11.json>` fills a missing
record under the existing contract. It uses the original 2026-10-07
pilot already identified by the frozen finite-area observers, not the
new candidate or its residuals. For each band and real phase, the scale
is the largest RMS of either physical side over that original history.
The correction uses the larger total-solution scale. Source hashes are
checked against the original observer report. The three quadrature
levels change these scales by at most 1.29e-8 relative; no acceptance
fraction has changed.

Recomputation from the saved signed arrays gives:

.. list-table:: P256 weak-Faraday measured controls, original-pilot scales
   :header-rows: 1
   :widths: 25 25 25 25

   * - Degree band
     - Worst residual plus uncertainty
     - Worst uncertainty
     - Passing comparisons
   * - 1--384
     - 0.000008691%
     - 0.00000004616%
     - 180 / 180
   * - 385--1536
     - 0.001688%
     - 0.00002443%
     - 180 / 180
   * - 1537--3072
     - 0.010566%
     - 0.0001732%
     - 180 / 180

The limits remain 0.1% and 0.01%, respectively. This is a **quadrature
and sheet-current source budget pass**, not a complete P2 pass:
magnetic normal-field source, image and boundary-table controls still
have to be combined.
Other longitude sectors and the monopole are identically absent in
this fixed m=6 experiment with an axisymmetric load; that symmetry
statement does not qualify general native forcing or asymmetric loads.
Small global weak residuals also do not remove the separate requirement
to test a localized interface source.

Reproduce the candidate audit with the numerical environment and
PYTHONPATH stated above::

   python scripts/tools/check_lifted_surface_modes.py \
     --history docs/validation/mage_panel_green_P256_history_2026-10-11.npz \
     --lower-flux docs/validation/mage_panel_green_P256_lower_flux_2026-10-11.json \
     --output /tmp/p256-surface-modes.json

   python docs/validation/mage_surface_source_control_2026-10-12.py \
     --output /tmp/p256-surface-source.json

The original-pilot scale driver is
``docs/validation/mage_frozen_surface_scales_2026-10-11.py``. It refuses
to overwrite its saved record. The aggregate review recomputes both
band norms and scales from the NPZ arrays rather than trusting the
reported pass counts.

The :download:`executed source-control snapshot
<../validation/mage_surface_source_executed_2026-10-12.tar.gz>` matches
the report's source hash. The live driver differs only in docstring
line wrapping required by Ruff. The focused observer, impedance and
distributional-curl tests pass all 78 cases; Sphinx builds with warnings
treated as errors. These checks do not replace the pending P2--P4 budgets.

Remaining source and limit controls (2026-10-12)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The :download:`current source snapshot
<../validation/mage_p256_controls_sources_2026-10-12.tar.gz>` retains
the diagnostic drivers, their physical implementations and the focused
tests, including uncommitted source. The aggregate review still sets
``full_model_accepted=False``. No state, load, input fit, model equation
or acceptance fraction changes in this validation round.

The independent magnetic-boundary audit recomputes the continuous-current
Green integrals instead of accepting the saved table as exact. It uses
actual angular orders 1572/2084/2596 at fixed radial Green order 192,
and Green orders 64/128/192 at fixed angular order 2596. The large angular
orders resolve the **diagnostic** harmonics through degree 3072, not new
evolving states. A nominal order below the polynomial exactness minimum
would not change the source quadrature and would not be a valid control.
The paired and terminating sheets have their own 64/128/256 radial check.
Both boundaries' coefficients acting on states and rates are saved for
reuse in normal-Faraday and energy checks. The run is not yet complete::

   python docs/validation/mage_boundary_source_control_2026-10-12.py \
     --output /tmp/p256-boundary-source.json

Potential ribbons at separator offsets 1e-5 and 1e-6 now have the three
independent integration levels 96/128/192. The current ribbons are still
running their 16/24/32 sequence on those same lines. The first, coarse
rule gives maximum closed-endpoint E_phi defects 5.10e-11 and 8.53e-11
V/m, respectively. Their increase toward the separator is **not** yet
a convergence failure or a pass: the corresponding current quadrature
increments and source controls have not finished. The aggregate review
retains these signed values and the missing controls explicitly.

The direct-layer energy run has completed angular orders 24/32/40 at
radial order 8. Its finest current-power differences from the independent
finite-field reconstruction are below 1.00e-10 of the frozen work scales;
the angular uncertainty is below 5.11e-11. The third column is the
difference of the two total powers, not the energy rate of the difference
field. Radial rules, source/tail controls and potential/current
orthogonality qualification remain required. This is not a full P4 pass.
