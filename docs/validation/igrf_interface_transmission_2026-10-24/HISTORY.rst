.. warning::

   Historical laboratory record, preserved on 2026-10-28. Statements such
   as "current", "running" or "complete" describe their individual experiment,
   not acceptance of today's model. Failed and superseded trials remain
   evidence, not supported alternative solvers. Start with README.rst in
   this directory and docs/source/igrf_validation.rst for the active path.
   The text below is preserved verbatim; do not append new status here.

IGRF interface transmission: physical conditions and numerical controls
=======================================================================

Status, 2026-10-28: experimental; full model validation is incomplete.
Complete-term energy forms now exist for all 4924 trial coordinates,
including the upper potential, reflection and every current cross term.
They are not yet accepted for evolution. A source-integrated upper
free-potential form removes that block's harmonic cutoff, but the
remaining current/potential harmonic pairings remain material.
Fresh coupled boundary work is running; no new coupled steady state
or dynamic trajectory has been accepted. See the assembly section below.

The earlier full-current radial check FAILED a convergence claim based
on the reference field alone: radial orders 8 and 12 differ by up
to 9.96% of an individual current's complete particular-field
energy. The aggregate matrix change is only 1.89e-6. The completed
current-space checks below record this failure; the matrix must not
be used as an accepted energy for a dynamic trajectory.
The contracted IGRF correction is now confirmed: the largest
selected-field change falls from 9.96% (radial 8 to 12) to 0.0411%
(12 to 20). Source order 18 to 24 separately changes 0.0143%.
The full 994-current 20/24 rule is now complete. Relative to 12/18,
the largest self-energy-scaled entry change is 0.0269%; the largest
magnitude generalized symmetric quotient is 0.203%. Both radial and
source quadrature change in this comparison. The quotient is sensitive
to the nearly dependent metric, not a rigorous error bound. This is
not an accepted total energy or a re-solved trajectory. The last
poloidal band still matters. The completed degree-65--96 evaluation
adds at most 0.0558% on three sensitive currents, without adding
physical modes. It passes independent source/interpolation checks.
The full lower-potential energy assembly is complete, including
every free/tied cross term. Its scaled quadratic form has no negative
direction distinguishable from roundoff in the spectrum check below;
it is not the full magnetic energy yet.
An earlier check identified underresolved radial interpolation of
high-harmonic current moments, independently of source quadrature.
The corrected degree-33--64 preparation now uses 40 radial nodes for
all currents. The energy-block section below records the direct check
and its correction; accurate integration of an interpolant alone was
insufficient. No new dynamic trajectory has been accepted.
The leading steady interface balance is implemented, but the paired
current/potential trial retains nonzero near-interface pointwise curls.
The corrected physical solution has small independently integrated
Faraday residuals on finite patches. A broader, matched spatial study
now tests 36 one-sided and crossing patches at three longitudes; its
status and limitations are recorded immediately below. Refining the
regular potential mesh alone does not cure the metre-scale pointwise
discrepancy.
Independent source identities and block solves place those tested
errors far below the discrepancy. Fixed-current and quadrature controls
now isolate a sensitive lower-potential equation, not a demonstrated
complete remedy. There is not yet an accepted dynamical trajectory or
accepted complete magnetic-energy matrix for this direct-source representation.

Complete-term energy and upper integration, 2026-10-28
------------------------------------------------------

``magnetic_energy.py`` combines the matching lower all-space form,
particular-current gap/ball energy, upper regular potential and reflected
field. It retains all potential/current cross terms and subtracts the
particular current's upper scalar trace from its potential correction.
This preserves the prescribed TOTAL upper tangential potential; closed
FACs are not erased merely because their total upper load vanishes.
Hashes and explicit field maps prevent mixing trials or geometries.

The completed ``magnetic-energy-l32-*`` and ``magnetic-energy-l64-*``
forms use all 4924 coordinates. Their scaled quadratic forms have no
negative eigenvalues, but minima near 1.76e-12 and maxima near 36.07
indicate strong near-dependence. No eigenvalue floor, rank truncation
or physical filtering has been applied. Positivity is not acceptance
of their accuracy or their use in an evolution solve.

``magnetic-energy-l32-upper-quadrature.json`` separates an upper
quadrature problem: the maximum self-energy-scaled change drops from
1.81e-2 at orders 32/48 to 2.34e-7 at 48/64. At trace degree 64,
``magnetic-energy-l64-upper-quadrature.json`` records 2.25e-1 at
upper orders 32/64, falling to 5.51e-6 at 64/96. These comparisons
retain the lower traces and current form. The finer upper runs reuse
the identical hash-checked lower harmonics, rather than repeating the
509-second lower projection. The combined degree-64 run took 551
seconds; upper-only refinements took 62 and 74 seconds.

A distinct harmonic-tail error remains: increasing trace degree from
32 to 64 changes some upper self energies by 36.9%, despite a relative
whole-matrix change of only 0.526%. Lower/current cross terms change
by up to 1.54% in self-energy scaling. Neither the large matrix norm
nor the nearly unchanged extreme eigenvalues detected these errors.
Harmonic and integration refinements must therefore remain separate.

The regular-ball source identity supplies a way to integrate upper
free-potential energy without increasing the physical state or imposing
a harmonic cutoff. For rho=-Delta_S psi at radius R, it is

.. math::

   H_{ij}=\int\rho_i(x)T_R(x,y)\rho_j(y)\,dS_xdS_y,
   \qquad T_R={R\over4\pi}\{I(t)-2\log(1+t)\},
   \quad t={|x-y|\over2R},

   I(t)=\int_0^1{-\log u\over\sqrt{(1-u)^2+4t^2u}}\,du.

Its spherical-harmonic eigenvalues are R^3/[l(l+1)^2]; its zero
monopole and finite diagonal R*pi/24 are retained. The code evaluates
the generating-function integral through real dilogarithms, including
its endpoint limits and the real extension used by periodic cusp
subtraction. There is no singularity shift or softened kernel.
Independent generating-function quadrature, Funk--Hecke eigenvalues
and mixed solid-harmonic volume energies test this identity.

``upper_potential_energy.py`` applies the existing weak Poisson-source
and periodic-curve quadratures to the actual 588 upper free potentials.
The auxiliary sources are not FACs or additional states. The source-order
refinements 16/24/32/48 change the maximum scaled entry by 3.38%,
0.791% and 0.400%. Their largest native-harmonic energy errors are
1.56%, 0.452%, 0.190% and 0.0563%. These are preliminary convergence
controls, not accepted upper energy. Reports and all-direction spectra
are recorded in ``upper-source-energy-convergence.json``. The completed
order-64 refinement, at the same 256 longitudes and kernel order 192
as order 48, reduces the maximum entry change to 0.0968% and the
largest native-harmonic energy error to 0.0237%. Its relative matrix
change is 0.0215%, and its scaled spectrum spans 0.3551--1.5203 with
no negative eigenvalues. ``upper-source-energy-refined-convergence.json``
preserves all five levels. The order-48 and order-64 runs took 366
and 694 seconds. Orders here are auxiliary source quadrature controls,
not physical trial degrees of freedom.
The previous executed all-space kernel is retained in
``potential-energy.parts/before-regular-ball-kernel.py``.

``--upper-free-energy`` in the full assembler replaces ONLY the
upper free/free regular-ball term. It leaves every reflected and
potential/current pairing explicit, with its harmonic convergence
still required. A free/free source form cannot stand in for the total
energy, nor for the untested dynamic Faraday identity.

``magnetic-energy-source-upper-q64-l64`` is the latest completed
combination using this source-integrated upper free/free block.
It retains all 4924
coordinates and every other term from the degree-64 assembly. It has
no computed negative eigenvalues, but the near-dependence remains.
This is still a convergence candidate, not an accepted evolution metric.
A driver regression verifies exact trace reuse and that replacing the
upper free/free form changes neither current cross terms nor the
compensating upper-current potential. The focused combined suite passes
221 tests; Ruff and the warning-as-error Sphinx dummy build pass.

``unrestricted-work-q24-s32-n128`` is the fresh coupled boundary-work
calculation. It evaluates both load laws on the same unrestricted trial,
with four workers and per-longitude checkpoints; it does not inherit
the older fixed-current lower solve. The source-only checkpoint files
are execution state, not a solved or accepted trajectory.

Coordinate conditioning and mixed-field errors, 2026-10-28
----------------------------------------------------------

``energy_conditioning.py`` separates two distinct numerical issues.
The weakest normalized energy directions of the original coordinates
are almost entirely combinations of the original and added regular
FACs. Their raw coefficient map is not close to singular; its singular
values span approximately 0.296--3.38. The pole envelopes make their
physical source functions nearly cancel, however. Merely checking
independence of raw polynomial coefficient columns misses this.

A QR of the known source functions supplies an invertible coordinate
change, retaining every FAC, sheet and physical boundary term. It uses
an explicitly numerical polynomial norm, not a new physical energy or
penalty. For caps, t*alpha removes the known grazing factor in this norm
only; alpha itself and all physical integrals remain unchanged. Fourier
integration is analytic and Gauss integrates the resulting polynomial
products exactly. The factor is formed from values, not normal equations.
Independent full-longitude source evaluation tests the norm identity.

On the unchanged full energy, this changes the self-energy-scaled
minimum eigenvalue from 1.76e-12 to 3.35e-10. The latter exceeds the
dimension-times-roundoff gate, 3.95e-11, without removing or flooring
any mode. This diagnoses coordinate conditioning, not missing physics.
Congruence of an already rounded matrix does not restore lost digits;
contracted source integration remains a separate check.

The same change allows all-direction uncertainty checks:

* Upper source order 48 to 64 changes the quadratic energy by between
  -0.1320% and +0.00508% over mixed fields normalized in the finer
  energy. This is an observed refinement, not a rigorous error bound.
* The energy-scaled Frobenius norm of the raw antisymmetric remainder
  is 0.2531%. It bounds bilinear quotients of these computed matrices,
  not the quadrature error. The raw forms remain unmodified.
* Holding both source-integrated free-potential energies and the
  particular-current energy FIXED, increasing the remaining harmonic
  traces from degree 32 to 64 changes some mixed energies by -22.61%
  to +17.92%. This isolates an unresolved harmonic contribution in
  the reflected/current pairings. It is not a 22.61% trajectory error,
  but it prevents accepting the complete energy for dynamics.

The reports are ``energy-source-coordinates-q64.json`` and
``energy-harmonic-cross-l32-l64.json``. Both refer to the identical
4924-coordinate physical trial. Positivity and small individual entries
would have missed the latter error. No new trajectory has been solved
with these coordinate factors or energy forms.

``energy-harmonic-cross-sensitive-fields`` saves the two extremal
diagnostic fields in the original physical coordinates. These are
not simulation states. Their finer total energies normalize to one,
but their separate lower-potential and current self energies are each
approximately 1.7e4: cancellation makes total-energy comparisons much
more sensitive than checks of individual pieces. The observed 32/64
changes are dominated by the upper/current pairings, contributing
-0.2658 and +0.1464 including both cross directions. The current/current
terms contribute +0.03894 and +0.03300. The lower/current contributions
are only +0.0007434 and -0.0001278, and the lower self-energy changes
are about 1e-11. This localizes the remaining comparison; it does not
prove the degree-64 answer wrong by 22.61% or establish its omitted tail.

``energy-sensitive-current-fields`` retains those exact current
amplitudes and the complete state probes, with provenance. The volume
driver accepts such explicit, hash-verified field maps and contracts
them BEFORE source integration. The degree-65--96 reconstruction
``volume-sensitive-l65-96-r60-q64-n256`` has completed on these two
fields, not a larger simulation space. Its current band adds
0.1440% and 0.1475% to their particular-current energies. Independent
source-order refinement changes sampled moments by at most 1.56e-11;
the largest sampled radial-interpolation discrepancy is 0.01772%.
Those checks alone do not settle the mixed-energy question. The
mixed-current driver test checks both regular and logarithmic
amplitudes at the source-integration call.

Complete mixed-field band check, 2026-10-28
------------------------------------------

``energy_band_check.py`` now completes that calculation. It projects
the same physical lower and upper potentials, including the current-tied
sources, and combines them with the disjoint current band. It subtracts
R*Bcf_current from the TOTAL upper scalar when constructing the magnetic
potential correction. Both cross directions are retained. The already
complete source-integrated lower and upper free-potential energies are
not counted again. The increment need not be positive, because only
part of the full energy uses the truncated harmonic representation.

An independent volume integral of manufactured divergence-free fields
tests this band identity, including the regular lower ball. Separate
tests check that an upper free field is not counted twice and that
contracting amplitudes before projection preserves the exact harmonics.
The updated source-energy/toroidal selection passes 90 tests; the
spectral-energy/workflow selection passes another 174 tests.

``mixed-sensitive-l65-96-q96-s64-n256`` is the first completed full
mixed-field result. Adding degrees 65--96 changes the two diagnostic
total energies by -2.138% and +2.076% of their degree-64 energies.
The particular-current contributions alone are +0.07598% and +0.05652%
on that scale: the cross terms are indeed the important remaining part.
This run took 397 seconds, including 359 seconds for lower traces.

For a coordinated comparison, the earlier degree-32 trace control must
also have its degree-33--64 particular-current energy subtracted: that
control deliberately kept the current energy at degree 64. With that
explicit adjustment, the energies of the SAME two probes are:

.. list-table:: Fixed diagnostic energies, approximately unit-normalized at degree 64
   :header-rows: 1

   * - Retained harmonic degree
     - Probe 1
     - Probe 2
   * - 32
     - 1.220890
     - 0.817378
   * - 64
     - 1.000000
     - 1.000000
   * - 96
     - 0.978619
     - 1.020763

The subtraction is ``C.T @ band_3_energy @ C`` from
``current-field-l64-r20-complete``, using the saved
``energy-sensitive-current-fields.field_amplitudes``. It is not
regularization or a new field. Thus the coordinated increments decrease
from -22.09%/+18.26% to -2.138%/+2.076% on the common degree-64 scale.
This is evidence of decreasing representation sensitivity in these
two deliberately sensitive fields, not a bound on the omitted tail,
all trial combinations or a dynamic trajectory.

The same-band potential/source quadrature refinement
``mixed-sensitive-l65-96-q128-s80-n384`` is now complete. Raising the
potential/source orders from 96/64 to 128/80 and longitude count from
256 to 384 changes the largest baseline-energy-scaled entry by only
2.90e-12. This run took 779 seconds. Separately, radial/Green orders
64/96 to 96/128 in ``poloidal-sensitive-l65-96-r96-g128`` change the
mixed energy by at most 2.62e-15 on the same scale. The latter holds
the source interpolation fixed; it does not certify that interpolation.
Both controls preserve the complete physical fields and free source
forms. ``mixed-sensitive-l32-l64-l96-controls.json`` records the
coordinated harmonic ladder, both refinements and their input hashes.
The observed 2% harmonic increment is therefore not explained by these
integration errors. It remains a spatial-representation check, not a
validated trajectory or an omitted-tail bound.

Independent checks ready for the coupled solve, 2026-10-28
---------------------------------------------------------

``steady_patch_checks.py`` now accepts ONE saved direct-source steady
solution. The older ``physical_patch_checks.py`` intentionally compares
a parent with a fixed-current lower-potential correction; it cannot
stand in for checking a newly coupled state. The new driver evaluates
all saved potentials, regular/logarithmic FACs and sheets together,
without substituting an older current vector or potential correction.
It reuses the existing shared-edge patch geometry and independently
integrated volume/sheet source measures.

Each lower patch records the two independent steady balances:

.. math::

   \oint_{\partial S}\mathbf E\cdot d\mathbf l=0,\qquad
   \oint_{\partial S}\mathbf K\cdot(d\mathbf l\times\mathbf n)
     +\int_S j_r\,dS+\int_{S\cap\Sigma}k_r\,d\ell=0.

The chart's area orientation is retained on both hemispheres. The
normal-current integral contains ordinary volume FAC separately from
the separating sheet's line contribution; there is no thin-area
replacement of the delta source. Both signed absolute residuals in SI
and dimensionless residuals are reported. The latter use each patch's
own perimeter times tangential-field RMS. Zero fields have no relative
scale, reported as null rather than a denominator floor.

The default six adjacent/combined patches at three longitudes on two
legs give 36 patches per rule. Rules ``12:24``, ``24:24`` and ``24:32``
separate perimeter quadrature from source integration. Independent
source-flux orders 24/48 check volume and sheet integrals. These are
diagnostic rules, not additional physical state coordinates. Perimeter
fields, currents and source fluxes are checkpointed with the same
state and code hashes; interrupted reporting can reuse those fields.
The driver explicitly rejects the unsolved unrestricted-basis checkpoint.

Analytic dipole tests check orientation, nonzero electric curl, current
continuity including the delta sheet, SI conversion, and insensitivity
to radial electric components in the tangential normalization. Workflow
tests ensure that both integrals receive the complete unchanged state
and that resuming uses the saved fields. The patch/workflow selection
passes 63 tests. This is readiness of the diagnostic, not a new IGRF
result or evidence that the outstanding Faraday error has disappeared.

After ``unrestricted-work-q24-s32-n128.npz`` is actually solved, run from
the repository root, replacing STEADY and NEW with the saved solution
and a fresh report path::

   python docs/validation/igrf_interface_transmission_2026-10-24/steady_patch_checks.py \
       --steady STEADY --rules 12:24 24:24 24:32 \
       --flux-orders 24 48 --workers 4 --output NEW.json

``steady_check.py`` remains the complementary upper/lower local,
endpoint-mapping and interface-trace check. Neither driver supplies
the dynamic magnetic-flux-rate term or accepts the energy matrix.

The post-assembly arithmetic control also has an end-to-end manufactured
test. An invertible current-coordinate change and diagonal equilibration
preserve a passive Hall-coupled system's forcing, equilibrium fields,
rates and complete energy balance, including mixed potential/current
observations. Both axes of H and D and the test axis of f must transform;
the nonsymmetric Hall part is not replaced by its symmetric part.
Five focused coordinate/uncertainty tests pass. The saved source factor
is hash-matched to the present reference and covers exactly its 945
regular-current coordinates starting at index 3930. This is preparation
for independently re-solving the completed D and f, not evidence about
the new physical solution's accuracy. The older linear-solve report
belongs to a different state and cannot certify this one.

The closed logarithmic FAC requires a distinct endpoint integration
check. Its conserved flux density tends to zero like t*log(t), with
t=pi/2-angle, so ordinary Gauss sampling converges only algebraically.
An independent dipole primitive exposes relative errors 1.4705e-5,
9.9096e-7 and 6.4437e-8 at orders 12/24/48 on a crossing patch.
This diagnostic error is far too small to explain the percent-level
electric mismatch, but can obscure a stringent current-balance check.

``normal_current_flux`` now integrates the known logarithm with product
weights on the SAME Gauss nodes. It uses the exact decomposition

.. math::

   \log(\cos\theta)=\log d+\log[\operatorname{sinc}(d/\pi)],
   \qquad d=\pi/2-\theta.

Here theta is the native apex-chart angle, not spherical colatitude;
sinc uses NumPy's normalized convention. The second term is smooth;
Legendre moments integrate the first against the interpolated
smooth flux density. No source is clipped, shifted or smoothed. Away
from the endpoint the ordinary rule is unchanged, and the sheet's
separate line integral is unchanged. Both the new coupled-state checker
and the older fixed-current comparison reuse this one flux integrator.

The corrected analytic crossing-patch error is below 4e-15 already
at order 12. Closed-only and cap-only controls pass on both hemispheres.
``log-patch-quadrature-tests.xml`` records the old-rule comparison and
the 71 passing patch/workflow tests. On the actual IGRF geometry, three
unit logarithmic source columns at three longitudes on both legs give
maximum consecutive relative flux changes 2.53e-14 and 6.11e-15 for
12/24/48. ``log-patch-igrf-quadrature.json`` retains all 18 probe results,
the precise state construction and input/code hashes. These are
prescribed diagnostic FACs, not a solved state or acceptance of the
Faraday, boundary or energy equations. The running boundary assembly's
input and numerical-dependency hashes remain unchanged.

Validation scales, clarified with the user on 2026-10-27: require
convergence of fields and integral balances at the spatial scales the
discretization represents. The fixed probes only tens of metres from
the idealized footprint remain stress diagnostics, not a standalone
acceptance gate. Do not remove their results, smooth the solution to
hide them, or replace independent validation by retained matrix rows.
Finite patches crossing the interface must satisfy Faraday circulation
with their matching magnetic-flux rate. Interface current/electric
balances and complete energy remain required. The manufactured checks
below are steady, so their exact flux rate is zero; they do not validate
the dynamic version of this identity or the physical FAC benchmark.

Broader patches and matched spatial refinement, 2026-10-27
---------------------------------------------------------

``patch_grid.py`` constructs adjacent cells in apex-radius/longitude
coordinates on either ionospheric footpoint. Signed incidence reuses
each physical edge exactly, so internal circulations cancel when cells
are joined. ``physical_patch_checks.py`` evaluates closed-side,
cap-side, asymmetric crossing and combined patches at longitudes
0.7, 2.7 and 4.6 radians, on both legs. No near-interface points are
discarded, and no electric field is smoothed. The patch bounds avoid
placing a whole edge exactly on the singular interface.

``potential_space_check.py`` solves three nested potential spaces:
1970, 2362 and 3146 coordinates, corresponding to two, four and eight
radial intervals, with every SH, trace, FAC, sheet and upper-boundary
choice otherwise unchanged. All three lower equations use the SAME
consistently integrated source forcing and bilinear form. Exact spline
knot insertion and congruence restrict this form to the coarser spaces;
no residual is fitted and no singular-value cutoff selects modes.
Independent scalar/gradient tests check the embedding. These remain
fixed-current controls, not coupled re-solves.

The completed canonical reports are ``corrected-physical-patches.json``
and ``corrected-potential-spaces.json``. Each of the 36 physical patches
is checked at perimeter orders 12 and 24 with source order 24. Patches
span 108--534 km across and 611--837 km along the footprint. The
``-source32`` reports separately refine source order at longitude 4.6
on both legs, keeping perimeter order 12 fixed. The ``-q12`` reports
are earlier snapshots, not the current acceptance record; the exact
earlier space-check driver is retained in its ``.parts`` directory.

.. list-table:: Maximum absolute physical circulation residual, parts per million
   :header-rows: 1

   * - Patch class
     - 1970 potentials
     - 2362 potentials
     - 3146 potentials
   * - Closed side only
     - 95.470
     - 71.188
     - 55.724
   * - Asymmetric interface crossing
     - 38.109
     - 20.632
     - 14.541
   * - Cap side only
     - 18.338
     - 5.918
     - 3.348
   * - Complete joined strip
     - 7.816
     - 8.903
     - 6.835

The across-patch RMS decreases from 24.56 to 15.80 to 14.12 parts per
million. 31 of 36 patches improve from the coarsest to the finest
space, but only 25 improve in the last refinement. The finest worst
case is a closed-side patch near longitude 4.6, not one of the original
four symmetric crossing loops. Its smaller field scale contributes
to its larger relative residual. The worst fine residual is 0.00557%
in this normalization, NOT a bound on electric-field solution error.

Perimeter refinement changes normalized circulation by at most
2.12e-8; source refinement at the tested longitude changes it by at
most 8.56e-13. Both are much smaller than the spatial residuals.
Physical voltage residuals range from 0.009 to 2.15 mV on the fine
solution. No extrapolated or corrected circulation is reported.

The electric fields themselves are compared on these same perimeters.
The worst relative tangential-field changes in successive refinements
are 149 and 196 parts per million, using the same parent-field scale.
The RMS across patches decreases slightly, from 43.37 to 42.21 parts
per million, and 31 patches have a smaller last field change. Thus the
fields change by less than 0.020% on these sampled perimeters, but the
maximum change is NOT decreasing. Three levels do not demonstrate
uniform asymptotic convergence, and no extrapolated solution-error
bound is claimed. Improving circulation does not certify every field
observable.

Current continuity is checked on the SAME perimeter fields, including
the actual separating sheet as a line source. Conserved endpoint FAC
flux is integrated independently at orders 24 and 48; it is not
inferred from the perimeter currents. At perimeter order 24, raising
source-flux order from 24 to 48 reduces the worst normalized balance
from 7.52e-9 to 1.75e-9. The largest source-flux quadrature difference
is 6.63e-9, so the smaller residual is not a rigorous accuracy bound.
Changing the perimeter Green source order from 24 to 32 at longitude
4.6 changes these current balances by at most 1.10e-12. In particular,
sheet flux is not omitted to obtain the small result. Independent
dipole-FAC and delta-sheet tests verify signs on both hemispheres.

The patch diagnostic's time-dependent sign and area convention is
tested independently with ``b=-sin(t)*z_hat`` and
``E=cos(t)*(-y,x,0)/2``. Electric circulation and magnetic-flux rate
are integrated at different nodes and orders on both hemispheres,
including asymmetric crossing cells. This validates the diagnostic,
NOT an IGRF transient or the ideal gap reconstruction.

Dynamic preparation: a concrete representation gap
--------------------------------------------------

The paired steady trial has ``interface_balance_scope='steady-only'``
and omits independent logarithmic potential curvature. It must not be
promoted unchanged to a transient. The local Faraday balance includes
the TOTAL normal magnetic-field rate:

.. math::

   \dot\beta_{\log}+2R_{tt}\chi_{\log}-R_{tx}j_{\log}=0.

Setting the rate term to zero was legitimate for the steady control,
not a general evolution condition. The new
``unrestricted_potential_coordinates`` in ``interface_balance.py``
restores all 196 independent logarithmic potential coordinates without
changing any old field or adding FACs. The tied lifting can remain an
invertible coordinate convention once those independent directions
are present; it must not impose the steady relation on the total field.

``unrestricted-potential-reference.npz`` and its JSON record this basis
preparation: 3342 lower potentials, 588 upper potentials, 945 regular
current coordinates and 49 logarithmic current coordinates. The saved
``reference_state`` embeds the corrected fixed-current reference, with
the new coefficients initially zero. Its sampled sheet-current change
is 1.75e-15 relative. It is explicitly NOT a coupled equilibrium or
trajectory. No D, forcing or H is inherited, and the saved metadata
does not claim a solve.

The available ``volume-l96-r40-q80-n192-bounded.npz`` describes only
523 older current coordinates and no logarithmic-current family. It
cannot supply the current energy for this 994-current trial. New
source preparations below cover all 994 coordinates, but are not a
complete energy matrix. A valid
dynamic calculation still requires:

* work assembled for the unrestricted potential/current trial;
* magnetic energy for those SAME currents and potentials, retaining
  polynomial/logarithmic/sheet and potential/current cross terms;
* a coupled steady initialization and subsequent driven evolution;
* independent boundary mapping, current, finite-patch flux-rate,
  ribbon and energy checks on that same history.

Neither this basis extension nor the steady spatial results establish
these remaining claims. Reusing an older positive energy matrix or
injecting a small diagonal would change the equations and is not an
acceptable shortcut.

Complete current families in the energy integrals, 2026-10-27
------------------------------------------------------------

An implementation mismatch was found in ``volume_sources.py``: it
rebuilt a current basis from older experiment options instead of using
``current_amplitudes`` saved in the selected trial. That behavior is
removed. The current preparation reads those exact arrays, appends
the independent closed logarithmic family in the saved state order,
and verifies the trial and geometry hashes. It refuses a supposed
closed-log block containing cap or sheet sources. No old matrix is
padded to impersonate the larger trial.

Both shell-current moments and the complete source-space toroidal
energy now include the closed logarithm. It is added to the volume
current BEFORE forming the quadratic energy, retaining regular/log,
log/sheet and all other cross terms. The logarithm has no upper
endpoint current and does not create a new separating sheet. A graded
integration coordinate resolves its endpoint; no cutoff, smoothing,
singularity displacement or energy regularization is introduced.
Saved energy forms and harmonic bands now check logarithmic as well
as polynomial current-coordinate identity before reuse.

Independent dipole tests use ``curl(b)=alpha*B0`` directly. For
``psi=sin(theta)^2/r``, the axisymmetric field is
``b_phi=F(psi)/(r*sin(theta))`` with ``F'=alpha``. Integrating the
closed logarithm from ``psi=1/R`` fixes its magnetic field without
using the source Green kernel. Its energy, ordinary-FAC cross term
and sheet cross term agree with the new quadrature. Independent
direct-current projections check the lower endpoint and interior
spheres, including a near-upper sphere. These tests establish the
source/energy identities, not the loaded IGRF evolution.

The ``volume-full-l8-*`` preparations are modest harmonic/radial
integration pilots covering ALL 945 regular plus 49 logarithmic
coordinates. Degree 8 here is a diagnostic magnetic moment cutoff,
not the simulation state resolution. In particular it captures less
than 0.4% of the logarithmic reference's toroidal energy at the tested
spheres. The complete source-space Green integral supplies that
toroidal energy without raising an SH cutoff to resolve its tail.

``current_energy_check.py`` checks the regular and logarithmic parts
of the saved reference separately, and can test every current
coordinate with ``--all-currents``. It saves directed pairings rather
than symmetrizing away quadrature errors. The reports
``log-current-energy-q6-10-14.json``, ``log-current-energy-n192.json``
and ``log-current-energy-n256.json`` separate source-angle and
longitude refinement. At radii 1.1 and 1.4, angle-order 10 to 14
changes the two-field energy matrix by 1.73e-7 and 7.12e-8 in relative
matrix norm. Scaling each entry by its two self-energy norms instead
gives changes up to 3.89e-6. Longitude 128 to 192 still changes the
logarithmic contribution by about 0.05% at the lower sphere; the
aggregate matrix norm would hide that difference.
Increasing longitude count again, from 192 to 256, reduces that change
to 0.0193% at radius 1.1 and 0.00499% at radius 1.4. These differences
estimate numerical uncertainty; they are not rigorous error bounds.
The controlled ``log-current-energy-r12-control.json`` and
``log-current-energy-r20.json`` use identical source order 48 and 192
longitudes. Increasing radial interpolation from 12 to 20 nodes
reduces the worst direct-shell moment discrepancy over the two radii
and three current components from 3.73e-5 to 2.09e-6. This tests the
radial interpolation of the reference currents, not every trial
direction or a full magnetic-energy integral.

The ``all-current-energy-*`` reports test the full 994-coordinate
space at radius 1.25. Order 6 is inadequate: its symmetric toroidal
form has negative directions and a substantial net-current quadrature
error. At orders 12 and 18 the computed symmetric parts have positive
eigenvalues and the maximum net-current residual falls from 4.04e-8 to
4.78e-14. Eigenvalue signs of these approximate forms are not a
coercivity proof; their smallest eigenvalues are below the observed
quadrature changes.
Nevertheless some individual normalized energy entries change by
0.7% between these orders. The worst entry is the self energy of an
existing closed FAC mode with polynomial degree 5 and longitude order
20, not an extra source direction introduced by this audit.

The final comparison, at FIXED 192 longitudes, increases angle order
from 18 to 24. Its largest entry change divided by the two self-energy
norms is 2.23e-6; its relative matrix-norm change is 4.08e-9. Maximum
net current is 4.42e-14. Separately, longitude 128 to 192 at fixed
angle order 18 changes the largest scaled entry by 2.80e-4, still the
larger uncertainty. ``current-energy-convergence.json`` records these
comparisons, the matrix hashes and unmodified reciprocity/eigenvalue
diagnostics. No state resolution changed in these integration tests.

These are convergence diagnostics, not permission to use the coarse
form in a dynamic solve. There is still
no complete gap-plus-ball energy, coupled equilibrium or trajectory
for the unrestricted potential trial. The current-sector results do
not establish that the outstanding Faraday discrepancy is fixed.

Earlier source implementations and the executed check drivers
are preserved under ``log-current-energy.parts``. The geometry hash
in ``unrestricted-potential-reference.json`` is now explicit, checked
against its already hash-verified correction report; its numerical
arrays and reference fields have not changed.

Potential-source and poloidal energy blocks, 2026-10-28
------------------------------------------------------

``potential_source_energy.py`` removes a nested Green evaluation from
the FAC-tied lower-potential energy. For weighted endpoint source
``rho = kappa*j_r`` (including actual sheet line measures), let
``chi = (-Delta_S)^(-1) rho``, with the inverse acting on the
zero-mean part. Composition with the Laplace single layer gives

.. math::

   H_\infty(G\rho_i,G\rho_j)
     &= \iint \rho_i(x)T(x,y)\rho_j(y)\,dS_xdS_y,\\
   T(x,y) &= \frac{a}{4\pi}\left[1-2\log\left(1+
                   \frac{|x-y|}{2a}\right)\right].

This is an exact bounded kernel, not a softened singularity. Its
finite diagonal is retained, and its monopole is zero. The physical
FAC and CF current are not replaced by their mean-free weighted
source. Here H denotes the magnetic-field Gram; physical energy
also carries the audit unit conversions and ``1/(2*mu0)``.
The Gram includes the regular lower ball and decaying exterior;
finite-gap reflection and every other field pairing remain necessary.

The source contains the saved cap/sheet lifting and independent
closed logarithms, summed before pairing. Of its 398 possible current
columns, 99 have identically zero tied potential. Those current
coordinates remain in the trial and in the other energy blocks.
No dynamical direction is discarded.

The plain point-pair rule resolves this bounded kernel slowly because
of its diagonal cusp. The periodic curve rule subtracts a local chord
model, integrates that model's Fourier coefficients accurately, and
adds the unmodified geometric remainder. This is an integration
decomposition, not a replacement field or geometry. At fixed 192
longitudes, transverse orders 24, 36 and 48 give successive worst
self-energy-scaled entry changes of 0.367% and 0.0940%. At order 48,
longitude refinement from 192 to 256 changes the worst entry by
0.0123%. The latter comparison also raises the model integration order
from 128 to 192; a separate fixed-grid model-order check changes the
worst entry by only 2.58e-8. Matrix-norm changes are much smaller and
would hide the high-longitude logarithmic columns.

``potential-source-convergence.json`` and
``potential-kernel-convergence.json`` record the comparisons and
hashes. They are observed integration changes, not bounds on every
linear combination of a nearly dependent trial. The source-only
Gram is not the complete lower-potential Gram. In particular the
regional free-potential self and cross blocks remain outstanding.

Free harmonic/source cross energy needs no new singular integration.
For harmonic coefficients C and source moments ``M = integral Y*rho
dS``, ``harmonic_source_pairing`` evaluates
``C.T @ diag(a/(2*l+1)) @ M``, omitting the gauge mode. This keeps
all cross terms without replacing the source's complete self energy
by a harmonic truncation. Independent radial integrations of solid
harmonics in the ball and infinite exterior check the expression.

``poloidal_energy.py`` adds disjoint harmonic bands of the free
particular current field. It integrates Br and Bcf from the same
radial Green reconstruction, including the regular lower ball,
while deliberately excluding Bdf, whose complete source form is
separate. All 994 current coordinates and their cross terms remain.
For bands 1--32, raising radial/Green quadrature from 20/48 to 32/64
changes the worst self-energy-scaled entry by 4.93e-9. This checks
integration of the stored source interpolant, not its interpolation
accuracy or missing harmonic tail. The 17--32 band still contributes
1.26% of the matrix norm and almost all the poloidal energy of some
longitude-24 modes. Therefore degree 32 is not accepted as complete.
``poloidal-quadrature-convergence.json`` preserves this distinction.

The subsequent 33--64 band is now prepared for the same 994 currents.
The relative matrix increment falls from 1.26% (adding 17--32) to
0.0592% (adding 33--64). Individual poloidal self energies are more
sensitive: the largest increment is 5.74%, in an existing closed
FAC with polynomial degree 5 and longitude order 0. Thus the problem
is not confined to the added logarithmic family. This percentage
refers to that direction's POLOIDAL energy, not its full energy or
its solution error. Among logarithmic directions the largest increment
is 2.13%. For the saved reference, the four band contributions are
6.13912e-11, 1.09266e-12, 4.48790e-13 and 2.11758e-13 in audit Gram
units. These are unaltered partial sums; no tail is estimated and
added to the form.

At degree 64, the radial/Green 20/48 to 32/64 check has worst scaled
entry change 8.80e-6, still much smaller than the harmonic increment.
``poloidal-band-convergence.json`` and
``poloidal-l64-quadrature-convergence.json`` record the two separate
comparisons. Source angular/radial interpolation and the remaining
harmonic tail still need uncertainty checks. No degree-64 completion
or full-model convergence is inferred from the small aggregate norm.

A subsequent independent check finds that the 20-node radial source
interpolation is NOT adequate at degree 64. The regular/logarithmic
reference fields and current coordinates 454, 493 and 993 are checked
at radii 1.1, 1.25 and 1.49. Direct source orders 48 and 64 agree to
2.06e-12 or better in componentwise harmonic L2 norms. The stored
interpolant, however, differs from the direct poloidal-driving j_df
moments by up to 6.53%, and from some j_r moments by up to 38.0%.
``poloidal-source-check-l64.json`` records every component and field.
These percentages describe current moment errors, not magnetic
energy or solution errors.

Consequently, the preceding degree-32/64 increments mix harmonic
truncation with radial interpolation error: they are NOT clean
harmonic-tail estimates. The accurate energy quadrature integrates
the stored interpolant and therefore cannot discover this defect.
The earlier small interpolation errors at degree 8 did not establish
accuracy after increasing the harmonic integration degree. This
requires a source-representation correction, not a boundary-law
change, energy floor or smoothing of the FACs. A contracted 20/40/60
source-node control tests that correction before another full assembly.

That control is complete in ``poloidal-radial-refinement.json/.npz``.
It retains the five fields above and checks the high-degree 33--64
band at the same three independent radii. In this band's own norm,
the worst current-moment error falls from 0.723 at 20 radial nodes
to 1.40e-6 at 40 and 1.64e-7 at 60. The larger 20-node percentage
uses a high-band-only denominator; it does not contradict the 6.53%
all-harmonic j_df discrepancy above. The selected band energy changes
by 0.325% from 20 to 40 nodes, then by only 3.21e-9 in the same
self-energy-scaled entry measure from 40 to 60. Its radial energy and
Green rules are held fixed at 48 and 80, respectively.

Thus increasing the SOURCE interpolation order resolves this tested
defect without changing the currents, geometry, equations, physical
trial or interface singularities. Merely increasing the subsequent
energy-integration order did not. This is a demonstrated correction
for these five fields, not an all-coordinate source rebuild, a bound
on the omitted angular tail, or a new dynamic solution. The numerical
data are produced by the executed source/radial check scripts in
``potential-energy.parts``; the 40- and 60-node contracted sources are
also saved independently.

The full-current preparation ``volume-full-l33-64-r40-q48-n192.npz``
is now complete. It applies the source-interpolation correction to
all 994 columns. ``poloidal-l64-corrected-r48-g80.npz`` integrates
that corrected band together with the unchanged lower bands.
Compared with the preceding 20-node-source form, the largest
self-energy-scaled entry changes by 7.56e-5; the matrix-norm change
is 7.14e-7. This full-space comparison also increases energy/Green
quadrature from 32/64 to 48/80, so it is not a source-only difference.
``poloidal-full-radial-correction.json`` preserves that distinction.
It does not establish the omitted harmonic tail.

The gap option ``current_energy_check.py --radial-order N`` now
integrates the same complete toroidal source form through the shell,
saving its directed volume/sheet pairs and all radial measures.
The reference-field radial checks use two separate columns (regular
and logarithmic), not only their sum; all-current assembly additionally
requires ``--all-currents``. Neither mode supplies potential energy,
poloidal energy, boundary work or a new trajectory.

The completed reference checks at radial orders 8 and 12, both with
source order 18 and 192 longitudes, change the worst scaled entry by
1.74e-8. Maximum net volume-plus-sheet current is 1.42e-17 in audit
units. ``gap-toroidal-reference-convergence.json`` records this
comparison. It supports the radial integration for these two fields,
not all 994 possible current combinations.

The complete 994-coordinate gap form is now assembled in
``gap-toroidal-all-r12-q18-n192.json`` and its saved directed pairings.
``current-field-l64-r12-complete.npz`` combines it with the corrected
poloidal field, including its regular lower ball. All input and
coordinate identities are checked before addition. This is the
particular CURRENT field's energy, not the total magnetic energy:
free and tied potentials, their cross terms and upper reflection
still need completion. The raw current form is not symmetrized or
regularized. Its relative reciprocity defect is 9.98e-8. The smallest
eigenvalue of its self-energy-scaled symmetric part is 1.98e-12,
small enough that its sign alone does not certify accuracy or
positivity of the exact form for every near-dependent combination.

The degree-33--64 poloidal band contributes up to 2.62% of a current
coordinate's COMPLETE particular-field self energy (current 493),
and up to 1.39% among logarithmic coordinates. This is a retained
band increment, not an estimate or bound on the omitted tail. It
rules out declaring angular convergence from the small aggregate
matrix change alone.

The second all-current radial rule is now complete. In
``current-field-full-space-uncertainty.json``, changing radial order
8 to 12 changes the worst self-energy-scaled entry by 0.0996
(current 454), despite a relative matrix-norm change of only
1.89e-6. Generalized symmetric Rayleigh quotients of this difference
against the reference current energy range from -0.553 to +0.246.
These quotients are roundoff-sensitive because the metric is nearly
dependent, and are observed differences, not rigorous error bounds.
They nevertheless prevent interpreting the small aggregate change
as full-space convergence. No low-energy mode is discarded. In the
same metric, the last retained poloidal band reaches a quotient of
0.0592, larger than its largest diagonal fraction.

``current_energy_check.py --current-indices 454 493 993`` now retains
the regular and logarithmic reference fields AND those independent
unit-current directions. Their mixed pairings are saved. A radial
order-20 control, independently comparing source orders 18 and 24,
isolates the cause without repeating every 994-by-994 pairing.
This contraction is an error-isolation experiment, not a reduced
simulation or approval of untested current directions.
It is now complete: ``selected-current-radial-convergence.json``
keeps the poloidal block fixed and compares all pairings of these
same five fields. The largest complete-particular-energy-scaled
change falls from 0.0996 (radial 8/12) to 4.11e-4 (12/20), at
fixed source order 18. Holding radial order 20 fixed, source
orders 18/24 differ by 1.43e-4. Thus both errors matter, and are
separated instead of attributing their sum to spatial resolution.
The corrected full-current assembly uses radial order 20 and source
order 24, retaining 192 longitudes and the same physical current
space. Its output is ``gap-toroidal-all-r20-q24-n192.json``; a
partial checkpoint directory is not a completed validation result.

That assembly is now complete. ``current-field-l64-r20-complete.npz``
combines it with the same corrected poloidal field. The comparison
``current-field-full-space-r20-uncertainty.json`` records a maximum
scaled entry change of 2.68739e-4 at current 454 and generalized
symmetric quotient range [-0.002029, 0.001124]. This changes BOTH radial
order 12 to 20 and source order 18 to 24; the older report's generic
``toroidal_radial_refinement`` label must not be read as radial-only.
The observed aggregate change is 5.20e-9, much smaller than the
individual/mixed-direction changes. No current is removed, filtered,
or given an artificial energy floor. The last poloidal band remains
2.62% of a coordinate self energy and 5.92% in the generalized test;
this is not an omitted-tail bound.

``volume_sources.py --current-indices 454 493 993`` prepares the higher
65--96 evaluation band on the exact saved current maps. It contracts
before integration and saves the original field map. This is a
diagnostic subset, never a reduced simulation. Full-current toroidal
assembly explicitly rejects such a contracted preparation.

The completed selected preparation uses 60 radial interpolation nodes,
source order 64 and 256 longitudes. ``poloidal_energy.py`` now checks
its interpolant against direct moments at independent radii and source
order 80, and compares the added band with the matching full current
energy. At radii 1.1, 1.25 and 1.49, maximum componentwise relative
interpolation errors are 6.34e-10, 4.48e-9 and 1.57e-7, respectively;
source-order changes are at most 4.22e-13. Energy/Green orders 48/80
and 64/96 differ by 3.61e-13 in the new band's self-energy scale.

The new band's fractions of the refined particular-current energies
are 0.002694%, 0.055834% and 0.023336% for currents 454, 493 and 993.
For comparison, their preceding 33--64 band contributes 0.022344%,
2.61444% and 1.39197% using the SAME denominators. This is useful
evidence of a decreasing tail on these fields, not a bound on all
currents or on the remaining infinite tail. The three fields are a
closed degree-five axisymmetric FAC, a closed degree-five cosine-20
FAC, and the independent closed logarithmic sine-24 FAC.
``poloidal-selected-l65-96-r64-g96.json`` and
``poloidal-selected-l65-96-quadrature.json`` retain these checks.

``closed-polynomial-radial-check.json`` independently reproduces the
radial failure without IGRF, Green kernels or interpolated sources.
In a unit dipole, ``b_phi=F(psi)/(r*sin(theta))`` and ``F'=alpha``
give the magnetic field of a closed degree-five FAC exactly. Its
radial energy errors at orders 8, 12 and 20 are 9.61%, -0.0334%
and -6.53e-14 relative, respectively. In contrast, the constant
closed FAC is already accurate to 1.58e-8 at order 8. Thus accuracy
on a smooth reference does not determine the radial rule needed by
the full current space. Independent angular orders 32/48 and an
adaptive radial integral agree in this benchmark. A regression also
checks the real source-space gap-energy implementation at radial
orders 8 and 20 against this analytic field; it passes without
altering source modes or a physical regularization.

The direct boundary-work assembly now accepts the unrestricted
potential/regular/logarithmic trial. It includes the log current and
its tied lower potential before evaluating both Hall directions.
The closed log family has no upper endpoint load, but its volume
poloidal field and compensating upper potential remain in the energy
contract. Manufactured load maps verify all old/new cross terms and
checkpoint reuse. This implementation does not itself provide a new
coupled solve.

Lower-potential energy: independent quadrature controls
-------------------------------------------------------

``weak_potential_energy.py`` tests the actual free lower scalars by
the identity ``rho[f] = integral grad(chi).grad(f) dS``. This rho is
an auxiliary Poisson source, not a physical FAC or additional state.
The same bounded kernel used for tied potentials supplies its
all-space magnetic energy. Shared panel endpoint fluxes are retained,
including when they cancel; no interface width or kernel shift is
introduced. Solid harmonics and an independent integration-by-parts
test check source signs, measures, cross terms and endpoint flux.

The first nodal weak-source controls expose two different errors.
Source moments converge under radial refinement, but a plain
point-pair kernel aliases high longitude modes even when those modes
are fully sampled. Independent Fourier integrals demonstrate this
error on modes 24 and 32; the continuous periodic curve integral
recovers their analytic self and cross energies. The IGRF controls
therefore keep moment accuracy and kernel-integration accuracy
separate. A small error on the smooth reference is not acceptance
of every individual potential coordinate.

The continuous radial variant differentiates a polynomial flux
within each open Gauss panel and retains its signed endpoint traces.
This is the weak source of that interpolated flux, rather than
concentrating all weak-source action at interpolation nodes. Only
first derivatives of the actual scalar are sampled; no pointwise
second derivative at a pole or singular interface is guessed.
Radial and longitude convergence of its energy must be demonstrated
before it supplies a complete physical Gram matrix. These controls
are explicitly not a new trajectory or full-model acceptance.

The selected IGRF controls include the actual reference potential,
two native harmonics and six regional/logarithmic directions.
With the continuous source, the order-10 moment check reaches
1.13e-6 or better, while energy changes from order 6 to 10 still
reach 2.00% in self-energy-scaled entries. Increasing again to order
14 reduces the largest change to 0.298%, with longitude and kernel
orders fixed. ``continuous-potential-convergence.json`` records the
same nine coefficient vectors at each rule. The moment identity alone
therefore does not validate the energy quadrature. The nodal and
continuous rules agree much more closely on the smooth reference
than on every selected direction. These controls are preserved;
they have not been promoted to the full potential matrix.

Periodic kernel evaluation batches source curves into BLAS products
without materializing a global kernel. Direct Cartesian distances
avoid both large three-component pair tensors and cancellation in
the squared-distance dot-product formula. Analytic mode-24/32 and
odd/even Fourier tests verify batched/unbatched equivalence. These
are computational changes only, not accuracy corrections or altered
physical modes.
On the same nine-field IGRF order-10 control, batching reduces the
recorded runtime from 374 to 249 seconds and changes the largest
self-energy-scaled entry by 1.94e-14. These are observed local timings,
not a hardware-independent speed guarantee.

The final updated focused selection passes 268 tests in 240 seconds,
including the full-family work assembly and independent source-flux
identities, kernel batching and the closed degree-five gap benchmark.
These tests do not override the failed convergence checks above.

Joint free/tied potential energy, 2026-10-28
-------------------------------------------

The source-curve kernel now evaluates rectangular pairings directly,
without zero-padding every source by every other field. Both cross
directions are integrated independently. Analytic Fourier integrals
and a non-axisymmetric zero-padded control check the same operation.
This adds no state, current, singularity width or physical assumption.

``weak_potential_energy.py --tied-source-order`` now retains the free
potential fields AND separate current-tied fields. The exact saved
coefficient maps identify both. Its moment checks and the purely
harmonic/source cross identity are independent of the assembled
quadratic form. The harmonic identity uses the trial's native degree,
not an unrelated diagnostic moment cutoff. Exactly zero tied
potential does not mean zero FAC or zero total magnetic energy.

``joint-potential-radial-convergence.json`` compares 14 fixed fields:
the nine earlier free fields, the separate regular/log reference
liftings, and tied-potential current directions 100, 348 and 993.
At fixed 128 longitudes, kernel order 128 and tied-source order 32,
free-source orders 10/14 give these maximum self-energy-scaled changes:

* free/free: 2.98260e-3;
* free/tied: 7.97212e-6;
* tied/free: 7.97163e-6;
* tied/tied: zero (the same rule, not an independent validation).

Thus the free self block dominates THIS refinement, not the tested
cross terms. It does not exclude an error common to both rules. A
192-longitude run keeps the other rules fixed and also evaluates the
exact harmonic/source cross identity. The full potential matrix,
upper reflection, current/potential pairings and a coupled trajectory
are still outstanding.

The preceding combined focused suite passed 272 tests in 247 seconds.
Subsequent driver tests also exercise rectangular field maps, zero
tied directions, differing diagnostic/native degrees and rejection of
comparisons with changed free or current maps. Passing these tests
does not constitute dynamic IGRF acceptance.

The longitude control is now complete in
``joint-potential-longitude-convergence.json``. At fixed source and
kernel orders, 128/192 longitudes change the maximum scaled entry by
4.94e-4: free/free 3.03e-4, free/tied 2.18e-4, tied/free 2.25e-4 and
tied/tied 4.94e-4. On the fine rule, the independently evaluated
harmonic/source identity differs from the two cross directions by at
most 8.72e-7 and 1.35e-6 in self-energy scaling. Thus reciprocity alone
is not the only check. Source quadrature shared by both sides of that
identity still needs its own refinement, as recorded for tied sources.

``joint-potential-full-q14-n192-k128-t48`` has assembled all 3342
free lower potentials and 398 tied-potential coordinates, including
their exact zero-potential directions. This is the all-space LOWER
potential block, not total magnetic energy or a coupled trajectory.
The complete-term assemblies above now combine it with current, upper
and reflected fields; their remaining convergence checks are separate.
The full assembly is a quadrature control, not automatic acceptance
of every field from selected-field results.

The full assembly completed in 7486 seconds. All entries are finite;
there are no negative diagonal entries and the 99 exact zero-potential
directions have exactly zero rows and columns. Independent free-to-tied
and tied-to-free integrations differ by at most 2.98e-5 on the
self-energy scale (1.20e-6 relative matrix norm). The native-harmonic
cross identity, checked on all 1088 harmonic free fields, differs by
at most 6.04e-5 in that scaling. The maximum free-source moment identity
error is 4.73e-8. These are checks of the complete assembled block,
not just the earlier fourteen selected fields.

``joint-potential-full-spectrum.json`` additionally checks mixed
directions. After scaling by nonzero self energies, the symmetric
quadratic form has eigenvalues from -9.76e-16 to 36.06. Its 73 computed
negative eigenvalues are at roundoff, not evidence of resolved negative
energy. No rank cutoff, positive floor or repair was applied to the
stored form. Exact zero-potential directions are omitted only from
this normalization, not from the physical current trial. Positivity
within this numerical check is not quadrature convergence for every
near-dependent combination, nor a test of the complete magnetic energy.

Full-potential pairings checkpoint one accumulating matrix per block
(free, tied and both cross directions). They do not retain a sequence
of large matrices. Resume requires identical actual quadrature arrays,
kernel/driver source and numerical-library versions. A regression
interrupts after one block, resumes the remaining curves, compares
with direct integration and rejects changed input fields. Polynomial
flux interpolation uses a fixed random seed for reproducible barycentric
weights; no physical randomness or regularization is introduced.

The updated combined focused suite passed 278 tests in 249 seconds.
The subsequent checkpoint test and updated 30-test potential-energy
module also pass. Ruff and the Sphinx dummy build pass. These are
implementation/identity checks, not the outstanding dynamic validation.

The preceding focused regression run passed 216 tests in 184 seconds,
including the harmonic/source cross term, the complete-gap driver's
radial measure and saved cross terms, and rejection of comparisons
across different physical geometries. These are numerical/physical
identity tests, not full IGRF acceptance. Earlier executed source
drivers are retained in ``potential-energy.parts`` and
``log-current-energy.parts``.

Completed consistent physical solve, 2026-10-27
-----------------------------------------------

``paired-consistent-local8-q24-s32-polar-panels.json`` and its NPZ are
complete: all 128 longitude preparations were integrated with the same
split potential work rule. Every transported current and sheet remains
fixed. The lower algebraic residual is 5.04e-15; it is not an independent
physical acceptance measure.

The corrected normalized stress curls are 3.95% and 4.02% on the closed
legs, and 0.484% and 0.082% on the cap legs. Parent values were 4.90%,
5.77%, 1.41% and 0.202%, respectively. Correcting only the self-work
block while retaining inconsistent forcing had produced 56.4%, 38.0%,
15.1% and 13.9%. Thus consistent assembly removes that large artificial
amplification, but accounts for only part of the original pointwise
defect. These still use the stress normalization ``abs(curl E)/(|E|/a)``,
not a percentage electric-field error or a finite-patch balance.

``physical_loop_checks.py`` now checks the complete physical parent and
corrected electric fields on independent interface-crossing perimeters.
Every FAC, sheet and tied-potential Green field is reintegrated at those
points; only the free lower potential differs between the two states.
Separate perimeter and source orders test the two integration errors.
Both states use the same parent tangential-electric RMS normalization
on each loop, times its perimeter. Radial E cannot dilute that scale.
Raw voltages, physical patch dimensions and all evaluated fields are
saved. This physical normalization differs from the manufactured
problem's global driving-field scale; their percentages are not directly
interchangeable. Neither calculation implies a coupled trajectory or
complete energy validation. Preparation-log status statements below
record earlier stages; this section is the completed-solve status.

Completed physical finite-patch checks, 2026-10-27
-------------------------------------------------

``corrected-physical-loops-si.json`` is the canonical SI report. All
twelve evaluations are complete: four interface-crossing patches at
apex longitude 2.7 radians, each evaluated with perimeter/source rules
12/24, 24/24 and 24/32. The two footpoint legs and two transverse widths
are separate checks. The along-footprint widths are approximately
674--748 km. These are complete physical electric fields, including
every fixed FAC, sheet, tied lifting and upper potential, not the
manufactured problems described below.

.. list-table:: Signed physical circulation residuals at perimeter/source order 24/32
   :header-rows: 1

   * - Footpoint leg
     - Transverse width (km)
     - Parent (parts per million)
     - Consistent correction (parts per million)
   * - 0
     - 219
     - -1.280805
     - -1.168662
   * - 1
     - 230
     - 3.226238
     - 1.567844
   * - 0
     - 441
     - 1.130778
     - 1.458213
   * - 1
     - 462
     - 0.604693
     - -0.715106

Each number is ``1e6 * integral(E.dl)/(perimeter * parent_Et_rms)``.
Both states use the same scale on each patch. The corrected absolute
voltages are 0.235--0.415 mV, against tangential RMS fields of
0.119--0.136 mV/m. Increasing perimeter order 12 to 24 changes the
dimensionless residual by at most 9.90e-9; increasing source order
24 to 32 changes it by at most 1.34e-13. These are observed quadrature
differences, not rigorous error bounds or spatial-refinement errors.

The worst tested circulation decreases from 3.23 to 1.57 parts per
million. Two individual patches improve and two worsen, and the
tangential fields change by only 4.0--8.3 parts per million in the
loop-weighted norm. Thus the parent was already accurate in these
particular integral observables; the consistent solve is not a large
physical field correction. The metre-scale curl and finite-patch
circulation use different norms and scales and must not be compared
as if they measured the same percentage error. Signed area errors can
also cancel inside a loop. Four loops at one longitude do not establish
uniform spatial accuracy or all interface conditions.

This completes the targeted steady lower-boundary scale check. It does
not validate a re-solved coupled state, upper boundary or gap mapping,
the dynamic magnetic-flux-rate term, or full magnetic energy. The next
validation must keep those checks on the same coupled trajectory and
extend spatial coverage, rather than infer them from this fixed-current
control or from older energy histories.

Reporting correction: the original ``corrected-physical-loops.json``
omitted the electric scale ``B* L = 191.136`` from its SI-labelled
values. The stored electric arrays were correctly in audit units, and
all dimensionless residuals were unaffected. The SI report recomputes
observables from the unchanged hash-verified arrays and asserts that
every normalized residual is exactly unchanged. The executed original
driver is archived as ``corrected-physical-loops.parts/executed_script.py``;
the SI report separately records field-generation and reporting
provenance. Do not use the original report's voltage or V/m labels.

Recheck saved fields without repeating the Green integrations, using
a fresh output filename::

   python docs/validation/igrf_interface_transmission_2026-10-24/physical_loop_checks.py \
       --recheck-report docs/validation/igrf_interface_transmission_2026-10-24/corrected-physical-loops.json \
       --output /private/tmp/pynamit-physical-loops-si-recheck.json

Out-of-space solutions expose a separate approximation limit
-------------------------------------------------------------

The 2026-10-27 in-space manufactured tests below verify implementation,
not approximation of the real FAC-forced solution. The new
``approximation_check.py`` instead prescribes three analytic scalar
jumps outside the retained span, on the same IGRF geometry and with the
same sheet tensor. They are a smooth closed-leg exponential, a closed
``x^3 log(x)`` remainder, and a cap ``x^(5/2)`` remainder with a
nonconstant envelope. The synthetic drive is again ``-R K*``, so the
exact lower E is zero. This is an isolated, exactly compatible lower
problem, not a manufactured solution of all the IGRF gap loads.

``nonpolynomial-approximation.json`` shows that small global field error
can coexist with a large local curl, without FAC Green quadrature:

.. list-table:: Consistently integrated four-to-eight-interval re-solves
   :header-rows: 1

   * - Analytic target
     - Relative current L2 error, 4 to 8 intervals
     - Largest normalized probe curl, 4 to 8 intervals
   * - Closed smooth exponential
     - 1.12e-4 to 5.55e-5
     - 0.430 to 0.195
   * - Closed logarithmic remainder
     - 5.14e-4 to 3.30e-4
     - 5.82 to 6.77
   * - Cap fractional-power remainder
     - 3.33e-5 to 9.33e-6
     - 0.318 to 0.0153

Curls use the global manufactured Ohmic-field RMS divided by radius,
not the zero target E, and not the physical benchmark's local E scale.
Thus these numbers must not be compared as percentages of the real
Faraday discrepancy. Checks use different evaluation nodes and the
original near-footprint locations. Algebraic residuals are below 1.2e-15.

``approximation_controls.py`` holds the finest trial fixed and raises
work integration from order/longitudes 24/128 to 32/192, recomputing both
D and forcing. ``nonpolynomial-quadrature.json`` finds combined equation
changes below 3.94e-11 in the tested Pedersen dual norm. The global errors
and large local curls remain essentially unchanged. This isolates an
approximation limitation in these synthetic problems, not insufficient
work integration. It does not prove that the real FAC-forced error has
exactly the same cause.

Additional isolation checks on these saved coefficients found:

* Full-matrix versus contracted current evaluation differs by at most
  4e-12 at the tested stencils. The resulting raw curl difference is
  below 3e-7, versus approximately 0.10--0.15 for the logarithmic case.
* Halving the diagnostic stencil step from 2e-4 through 2.5e-5 keeps
  that case's leg-zero raw curls near -0.10136 (closed) and +0.151195
  (cap). Their variation is much smaller than the defect.
* The diagonally scaled potential matrices have conditions about
  1.39e7 and 1.10e8. Their symmetric parts remain positive. This is a
  conditioning caution, not evidence of algebraic overdetermination.
* Near-interface distance scans approach a finite dominant plateau;
  they do not show a dominant inverse-distance blow-up at these scales.
  Endpoint geometry has small nonzero third angle derivatives, so
  arbitrary-distance geometric regularity is not asserted. This is a
  separate finer-scale concern, not the demonstrated plateau mechanism.

The logarithmic remainder is mathematically relevant, not an arbitrary
rough test. A local flat example with variable
``kappa=-R_tx/R_tt=k0+k1*x`` gives, for ``psi''=-log(x)`` and the
weighted lifting ``chi_lift''=-kappa*log(x)``,

.. math::

   \partial_x E_t=-\kappa'\psi',\qquad
   \chi_{\mathrm{free}}=-\frac{k_1}{6}x^3\log x+O(x^3).

Here R_tt is set to one solely for this local identity. The leading
logarithmic curl cancels, yet a higher-order nonpolynomial potential is
still needed. The general IGRF coefficient also involves geometry,
resistance and tangential derivatives; this example is not that full
expansion. ``tests/test_igrf_approximation_checks.py`` verifies the
identity and the analytic manufactured gradients independently.

The new ``remainder_enrichment.py`` tests this mechanism before changing
the physical benchmark. It adds one closed radial profile,
``mu^2*(1-mu)^3*log(1-mu)``, with the existing longitude degree on both
legs: 98 free potential amplitudes, versus 3146 old amplitudes. Its
value, slope and curvature vanish at the footprint. It adds neither
FAC nor a leading transmission residue. Subtracting its Pedersen
projection onto the old fields is an invertible coordinate change,
not regularization or mode deletion. The complete Hall cross-work is
retained in both directions.

The original logarithmic target becomes exactly representable, so that
case is only an implementation check. A fourth target multiplies that
scalar by ``exp(1-mu)``; it remains outside the enriched span and tests
approximation independently. Analytic current derivatives and interface
limits have dedicated tests. This experiment does not change the
running physical solve or assert a complete IGRF asymptotic expansion.

``closed-remainder-enrichment.json`` records a mixed result at work rule
32/192, using independent 19/97 evaluation and two probe stencil steps:

.. list-table:: Original versus enriched space
   :header-rows: 1

   * - Analytic target
     - Relative current L2 error
     - Largest normalized probe curl
   * - Closed smooth exponential
     - 5.55e-5 to 3.28e-5
     - 0.195 to 0.0909
   * - Log remainder, now exactly in the space
     - 3.30e-4 to 1.51e-13
     - 6.77 to 9.48e-11
   * - Cap fractional-power control
     - 9.33e-6 to 7.82e-6
     - 0.0153 to 0.0626
   * - Independent exponential-times-log remainder
     - 1.89e-4 to 7.43e-5
     - 3.96 to 0.525

The independent log case improves by about 7.6 in maximum probe curl,
but the cap control worsens by about 4.1. Even the smooth case improves
in maximum while its closed-leg-zero probe worsens. This is evidence
that a small, physically admissible change in the trial space can
strongly affect local derivatives. It is **not** sufficient evidence
to adopt this one enrichment as a general fix. The exact log result
checks the implementation and cannot substitute for the independent
cases. All four global current errors improve; that is precisely why
global error alone must not select the space.

This isolated trial is retained as diagnostic evidence, not installed
in the physical benchmark. The next representation comparison should
resolve the neighboring closed and cap remainder spaces together and
retain these off-grid derivative controls. Do not promote an added
shape just because it eliminates one selected probe or target.

The near-footprint probe scale also matters. At longitude 2.7, the
angle offset 0.00375 used above corresponds to about 19.7/20.6 metres
from the footprint on the two closed legs, and 61.7/64.6 metres on the
cap legs, measured using the saved geometry. These are observation
distances, not sheet widths. They help explain why global field norms
need not control these local derivatives; they do not justify dropping
the checks or changing the physical interface.

Resolution budget versus representation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The saved ``direct-paired-local8.npz`` contains 4728 state coordinates:
3146 lower potentials (1088 degree-32 harmonics and 2058 regional
coordinates), 588 upper potentials, and 994 current/sheet coordinates.
For comparison, a complete scalar SH expansion through degree L has
L*(L+2) nonconstant coefficients: 5040 at L=70 and 6560 at L=80.
This is a count comparison, not a prediction of cost or conditioning.
The several experimental polynomial, Fourier, source-quadrature and
magnetic-evaluation orders are not additional full SH state spaces.
Quadrature and evaluation orders do not add dynamical unknowns.

The manufactured failures involve only one unknown scalar jump, no
volume FAC solve, and longitude modes 1 or 3 in the targets. Their
transverse profiles are nevertheless not globally band-limited: the
closed/cap joins permit curvature jumps or higher-order singularities.
Thus the evidence does not point simply to too many physical variables.
It points to poor control of local second derivatives by the retained
space and its field-energy error, near an idealized interface. It does
not prove that all remaining coupled-model defects have this origin,
nor that the old simulations met these same independent local tests.

``interface_refinement.py`` tests an alternative to adding one selected
asymptotic shape. It inserts potential spline knots at matched offsets
in apex radius on both footprint sides and both legs. Each successive
offset is halved; all old fields and the existing longitude degree are
retained. One level adds 196 amplitudes. These are local mesh degrees
of freedom, not a transition width or a modification of the interface
law. The full potential equation and manufactured forcing are integrated
together on a rule split at every knot. Each nested subspace is solved
independently, and all four targets retain their off-grid field and
two-step curl checks. None of these targets becomes exactly represented
by inserting knots into a piecewise-polynomial space.

``matched-interface-refinement.json`` confirms that the original block
and forcing are unchanged to below 3.94e-11 in the tested energy-dual
norm despite the new split work rule. The nested results are:

.. list-table:: Global fields and local stress probes are distinct
   :header-rows: 1

   * - Lower potential coordinates
     - Largest relative current L2 error, four targets
     - Largest normalized metre-scale probe curl
   * - 3146
     - 3.30e-4
     - 6.77
   * - 3342
     - 2.20e-4
     - 7.17
   * - 3538
     - 2.00e-4
     - 9.12
   * - 3734
     - 1.95e-4
     - 16.7

Every target's global current and electric errors decrease, but that
does not demonstrate local derivative convergence. Conversely, these
stress probes alone cannot decide accuracy of finite-area observables.
This mesh experiment is not promoted into the physical model.

``resolved_scale_checks.py`` evaluates the unchanged saved solutions on
closed loops that cross the interface, with held-out longitudes and
both hemispheres. Integrate every perimeter segment, split at all old
and new spline knots and at the chart join. Report measured physical
patch dimensions, and retain both order-16 and order-32 quadrature.
The dimensionless residual is circulation divided by perimeter times
the global target Ohmic-field RMS. It is not the earlier point-curl
normalization. Tests independently verify zero circulation of an exact
gradient and nonzero Stokes flux in an analytic dipole chart.

``matched-interface-resolved-scales.json`` contains three held-out
longitudes, both hemispheres and four patch widths. Longitudinal widths
are approximately 625--825 km. The maximum absolute loop residual over
the four manufactured targets and six patch locations is:

.. list-table:: Circulation / (perimeter * driving-field RMS), percent
   :header-rows: 1

   * - Transverse patch width
     - 3146 potentials
     - 3342 potentials
     - 3538 potentials
     - 3734 potentials
   * - 110--133 km
     - 0.1162
     - 0.06491
     - 0.05815
     - 0.05097
   * - 219--267 km
     - 0.09275
     - 0.04372
     - 0.03323
     - 0.03375
   * - 441--534 km
     - 0.06919
     - 0.02664
     - 0.02016
     - 0.01985
   * - 896--1080 km
     - 0.009666
     - 0.006555
     - 0.007527
     - 0.007366

Order-16/32 loop quadrature differs by at most 1.05e-12 in the
dimensionless residual (before multiplying by 100). The worst tested
loop error decreases at every refinement level, but not every patch
or target improves monotonically. This is useful finite-scale evidence,
not a proof of uniform convergence. The same unchanged solutions still
have the large metre-scale stress curls reported above. No filtering,
interface widening or modified governing equation produces this result.
It applies to manufactured lower problems, not yet to the physical
FAC-forced solution, gap mapping, dynamic flux rates or magnetic energy.

Compatibility and the decision after the running solve
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a current test with a transmission lifting,
``K_test=grad(psi)+n cross grad(chi_lift)``, the lower work contains both
the current/potential mapping term and
``-integral(chi_lift*curl_S(E))``. A passing combined current row therefore
does not independently certify either mapping or Faraday. A periodic
analytic counterexample in the new tests makes those two nonzero terms
cancel exactly. This is a limitation of finite weak tests, not a proof
that the continuum formulation is inconsistent.

The corrected physical solve isolates the known integration mismatch,
but does not alone settle all remaining causes:

1. Check retained equations by physical-field reintegration, separately
   from the algebraic matrix residual.
2. Check additional localized potential tests, local circulation/curl,
   and the interface limits on the same corrected field. Retained rows
   passing while these fail points to an unresolved approximation.
3. Test a targeted representation improvement first on the inexpensive
   analytic problems, with quadrature and stencil controls. Do not use
   another expensive FAC preparation as the first test of a new space.
4. Then apply the justified change to the physical problem. Its currents
   must be re-solved too; the running fixed-current lower solve is not a
   complete coupled steady state or a dynamic/energy validation.

No geometry, sources, numerical dependencies or inputs of the running
physical preparation were changed for these controls. Reproduce them::

   python docs/validation/igrf_interface_transmission_2026-10-24/approximation_check.py \
     --states docs/validation/igrf_interface_transmission_2026-10-24/direct-paired-interface-p12.npz \
              docs/validation/igrf_interface_transmission_2026-10-24/direct-paired-local8.npz \
     --output NEW-approximation.json
   python docs/validation/igrf_interface_transmission_2026-10-24/approximation_controls.py \
     --baseline NEW-approximation.json --rules 32:192 \
     --output NEW-approximation-quadrature.json
   python docs/validation/igrf_interface_transmission_2026-10-24/remainder_enrichment.py \
     --baseline NEW-approximation-quadrature.json \
     --output NEW-remainder-enrichment.json
   python docs/validation/igrf_interface_transmission_2026-10-24/interface_refinement.py \
     --state docs/validation/igrf_interface_transmission_2026-10-24/direct-paired-local8.npz \
     --baseline NEW-remainder-enrichment.json \
     --levels 3 --order 24 --longitudes 128 \
     --output NEW-interface-refinement.json
   python docs/validation/igrf_interface_transmission_2026-10-24/resolved_scale_checks.py \
     --study NEW-interface-refinement.json \
     --output NEW-interface-resolved-scales.json

Manufactured equations and curl sensitivity, 2026-10-27
-------------------------------------------------------

``manufactured_closure.py`` isolates the lower potential equation on the
actual saved IGRF geometry and 3146-coordinate refined potential space.
Three scalar jumps are prescribed analytically: a global degree-one
harmonic, a closed-leg polynomial bubble, and a cap bubble. The bubbles
have common value and first derivative at the interfaces, with different
curvatures on opposite sides. Their analytic currents are
``K*=n cross grad(chi*)``. An explicit manufactured drive ``-R K*`` makes
``E*=0`` an exact steady solution. The forcing uses independently coded
Cartesian resistance and reciprocal chart tangents, not columns of the
assembled matrix. No Green source integration supplies these inputs.

``manufactured-local8.json`` records two independent assemblies:

.. list-table:: Manufactured lower closure on the same IGRF trial
   :header-rows: 1

   * - Work rule (order, longitudes)
     - Maximum relative current L2 error
     - Maximum relative electric L2 error
     - Maximum normalized gradient-test work
   * - 12, 96
     - 5.85e-13
     - 5.03e-13
     - 2.88e-9
   * - 24, 128
     - 3.81e-13
     - 3.33e-13
     - 8.44e-11

Both solves are checked on a different 19-by-97 rule, split at the trial
knots. Near-footprint curl checks are below 9.2e-9, normalized by the
global manufactured Ohmic-field RMS divided by radius. The target E is
zero, so it is not used as a denominator. The independent gradient-work
test integrates ``K_i dot grad(Phi)`` for every potential test on the
closed sphere, using three Cartesian polynomial Phi. Its zero value
tests geometry, orientations, scalar conformity and surface integration.

These are successful regular-sector consistency tests, **not** a
singular-FAC manufactured solution, an approximation-error study for the
real forcing, or validation of the gap and its boundary loads together.
The prescribed currents are in the trial span; that makes this an exact
reproduction test rather than proof that the span resolves the real
solution. No physical benchmark input or running preparation was changed.

There is also a concrete explanation of the earlier block-only failure.
``potential_sensitivity.py`` retains the old forcing while comparing the
inherited potential block D0 with the independently integrated D1. If
``D0*c0=-f`` and ``D1*c1=-f``, then for each local curl functional L,

.. math::

   D_1^T z=L^T,\qquad
   L(c_1-c_0)=-z^T(D_1-D_0)c_0.

``potential-curl-sensitivity.json`` verifies this identity to better than
3e-12 in normalized curl. The work inconsistency is 1.9393e-4 relative
to the original potential field in the Pedersen energy-dual norm, but
it changes the two closed-side curls by -0.626705 and +0.465424 when
normalized by the original total local ``|E|/a``. Thus tiny global work
or scalar-power changes are not sufficient acceptance tests for a
local spatial derivative. This attributes the **known block-only
change**; it does not predict the pending consistently reintegrated
forcing or prove that its re-solve eliminates the original discrepancy.

The lower equation is not degenerating at these probes. In an oriented
surface frame, write ``J v=n cross v`` and ``b=B0/|B0|``. The symmetric
principal part of ``curl_S(R J grad_S chi)`` is ``J.T R_sym J``, with
eigenvalues ``etaP`` and ``etaP*(b dot n)^2``. Hall terms contribute to
the equation but not this principal ellipticity. At the four failing
closed/cap probes the eigenvalue ratios are 0.657--0.687, not near zero.
The separate magnetic-equator degeneracy is real and is not removed.

``tests/test_igrf_manufactured_closure.py`` additionally checks a curved
sheet analytically. In local units with mu0=1, for arbitrary transverse
psi and time function F,

.. math::

   B_0=e_z,\quad b=F(t)e_z\times\nabla\psi,\quad
   E=-z\dot F(t)\nabla\psi

satisfy divergence-free b, force-free current, constant-along-field-line
alpha, ideality, Faraday and local magnetic-energy balance. Choosing
``psi=abs(x-k*y^2)`` gives a curved sheet whose electric jump is normal;
there is no spurious delta curl(E). This rules out an inherent conflict
between evolving curved sheets and those gap equations in this example.
It does not prove existence for the selected IGRF boundary conditions.

The complete direct-source interface control has also finished.
``independent-interface-s32.json`` uses the unchanged paired parent
state, source order 32, eight longitudes, and chart offsets 0.015,
0.0075, 0.00375, 0.001875. All FACs, sheets and paired liftings remain:

.. list-table:: Finite-distance interface defects, largest to smallest offset
   :header-rows: 1

   * - Check
     - First offset
     - Last offset
     - Reduction per halving of chart offset
   * - Lower tangential E, leg 0
     - 1.1611e-4
     - 1.9160e-6
     - approximately 4
   * - Lower tangential E, leg 1
     - 8.8060e-5
     - 1.3539e-6
     - approximately 4
   * - Lower sheet-current balance, leg 0
     - 3.0066e-3
     - 3.9880e-4
     - approximately 2
   * - Lower sheet-current balance, leg 1
     - 2.9078e-3
     - 3.6071e-4
     - approximately 2
   * - Upper tangential E
     - 2.3210e-3
     - 2.7458e-4
     - approximately 2

Each row uses one fixed maximum field/current norm over the tested
approach, not a denominator that changes with distance. The lower
physical distance is quadratic in chart offset; the grazing current
has square-root spatial behavior. These are finite-distance limits,
not resolution or source-order convergence certificates. No persistent
electric jump is observed at these sampled interfaces. Free scalar and
gradient traces also approach their common limits. This narrows the
remaining discrepancy to the local boundary equation and its numerical
representation, rather than demonstrating an unbalanced jump there.
It does not exclude other longitudes, smaller scales, or missing volume
conditions; it does not convert the nonzero local curls into acceptable
steady solutions.

The new manufactured, symbolic and existing interface/quadrature controls
pass together: 55 tests. Ruff and the warnings-as-errors Sphinx dummy
build pass. The long consistent-current work preparation remains active;
none of its numerical dependencies were changed by these diagnostics.

Reproduce the completed controls::

   python docs/validation/igrf_interface_transmission_2026-10-24/manufactured_closure.py \
     --steady docs/validation/igrf_interface_transmission_2026-10-24/direct-paired-local8.npz \
     --rules 12:96 24:128 --output NEW-manufactured.json
   python docs/validation/igrf_interface_transmission_2026-10-24/potential_sensitivity.py \
     --parent docs/validation/igrf_interface_transmission_2026-10-24/direct-paired-interface-p12.npz \
     --refined docs/validation/igrf_interface_transmission_2026-10-24/direct-paired-local8.npz \
     --manufactured-report NEW-manufactured.json \
     --probes docs/validation/igrf_interface_transmission_2026-10-24/direct-paired-interface-p12-polar-rule-s48.json \
     --output NEW-sensitivity.json
   python docs/validation/igrf_interface_transmission_2026-10-24/interface_conditions.py \
     --steady docs/validation/igrf_interface_transmission_2026-10-24/direct-paired-interface-p12.npz \
     --order 32 --longitudes 8 --output NEW-interface.json

Equation-derived interface pairing, 2026-10-26
------------------------------------------------

The separating surface and its ionospheric footprint are stationary in
the prescribed background geometry. Finite-energy magnetic fields may
have jumps and integrable logarithms, but not a delta-function field.
Distributional Faraday therefore requires tangential E continuity across
the separating surface. It does NOT require continuity of its normal
component. At the footprint, orient x across the curve, t=n cross e_x,
and define the jump from negative to positive x. Current continuity and
Faraday give

.. math::

   [K_x]+j_{\mathrm{line}}=0,\qquad [E_t]=0,\qquad
   [K_t]=-\frac{R_{tx}}{R_{tt}}[K_x].

Here R is the same smooth sheet resistance as in the boundary law, and
the benchmark's lower drive is zero. The existing physical transmission
lifting implements this jump condition. It alone does not enforce the
next, logarithmic coefficient of normal Faraday. In physical transverse
distance x, set

.. math::

   j_r=j_{\log}\log|x|+\cdots,\quad
   \psi=-\tfrac12j_{\log}x^2\log|x|+\cdots,\quad
   \chi=\chi_{\log}x^2\log|x|+\cdots,\quad
   b_r=\beta_{\log}\log|x|+\cdots.

Using ``K=grad(psi)+n cross grad(chi)``, ``Delta psi=-j_r`` and
``E=R K`` yields the necessary balance

.. math::

   \boxed{\dot\beta_{\log}+2R_{tt}\chi_{\log}-R_{tx}j_{\log}=0.}

Smooth geometry and resistance derivatives contribute lower-order terms,
not this leading coefficient. At conjugate endpoints
``j_log = B0r alpha_log`` with ONE transported alpha_log. In dynamics,
beta_log is a coefficient of the TOTAL reconstructed magnetic field;
it is not an independently imposed normal field or a disposable term.
These equations specify necessary local conditions, not a proof of
global reconstruction or a complete expansion of every singular term.

``interface_balance.py`` now re-solves a steady trial satisfying this
leading balance. It first separates the regular potential span by a full
QR coordinate change. No singular-value threshold selects modes; every
regular potential, FAC and sheet remains. With the polynomial/grazing
current space, steady Faraday requires the 196 independent log-curvature
coefficients to vanish. A diagnostic solve tests precisely that subspace.

More importantly, the paired source path retains admissible log FACs:

.. math::

   \psi_{\log}=G(j_r),\qquad
   \chi_{\log}^{\mathrm{lift}}=G(\kappa j_r),\qquad
   \kappa=-R_{tx}/R_{tt},\qquad G=(-\Delta_S)^{-1}.

The second Green operator uses the mean-free source, as appropriate for
a scalar potential on a sphere. Its rotated gradient adds no FAC. The
source is weighted inside the integral; multiplying an already evaluated
gradient by a spatially varying weight would not preserve that contract.
The smooth continuation of kappa away from the footprint is a lifting
choice completed by the regular free potentials, not a new boundary law.

The source uses the potential trial's existing interface Fourier degree:
49 shared log-FAC coefficients replace 196 independent log-potential
coefficients. There is no separate log-potential order, radial polynomial
order, scalar interpolation grid or smoothing length. Work quadrature
and source accuracy are inherited from the recorded parent assembly.
The complete nonsymmetric system is re-solved, with both Hall cross
directions. Unretained original test residuals are also reported rather
than assumed zero. This representation is explicitly **steady-only**;
using its algebraic balance in dynamics would omit beta_log_dot.

Completed diagnostic, before adding the paired log FACs:

.. list-table:: Same independent probes and source order 48
   :header-rows: 1

   * - Observable
     - Original direct trial
     - Regular steady-domain re-solve
   * - Closed lower curl, leg 0
     - 0.179560
     - 0.00388897
   * - Closed lower curl, leg 1
     - 0.288232
     - 0.000732377
   * - Closed endpoint-mapping defect
     - 0.00299784
     - 0.00281842
   * - Cap lower curl, leg 0
     - 0.0828357
     - 0.0481223
   * - Cap lower curl, leg 1
     - 0.0213294
     - 0.00613745

Curls are normalized by local ``|E|/a``: these are NOT relative field
errors. The closed probe is at angle pi/2-0.00375, longitude 2.7; cap
probes are at angle 0.00375, longitude 0.7. Stencil step is 5e-5. The
3895-coordinate diagnostic has algebraic residual 3.33e-15, but nonzero
independent curl and mapping errors remain. It is not an accepted model.

The paired 3944-coordinate solve is complete, but fails independent
electric checks. At the same probes its closed-side normalized curls
are 0.0490020 and 0.0576590, worse than the regular control above;
the mapping defect is 0.00320333. Cap lower curls are 0.0663255 and
0.00798667. Thus satisfying the leading interface balance is necessary
but does not resolve the remaining boundary problem. No matching
magnetic energy or dynamic trajectory has been produced.
The symbolic interface/rate checks, unchanged regular-span tests and
both source-family boundary assembly tests pass in a 99-test focused run.
The real dipole Green-field test independently checks the pairing on both
legs: halving chart distance from 0.015 to 0.0075 to 0.00375 gives an
approximately constant curl increment for the isolated log FAC. The
paired increment is over a thousand times smaller and decreases by
roughly a factor of 3.5 each time. Its bounded remainder is not asserted
to solve the full boundary problem. Both Hall cross directions and
deterministic cached/threaded assembly are tested separately.

The regular-domain distance check also completes: at closed chart
distances 0.0075, 0.00375 and 0.001875, leg-0 normalized curls are
0.00388817, 0.00388897 and 0.00386886; leg-1 values are 0.000743706,
0.000732377 and 0.000700580. The former logarithmic growth is absent
over this range, but the finite residual and approximately 0.00282
endpoint-mapping defect remain. This is not a convergence certificate.

Separating the remaining error, 2026-10-26
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The new checks keep the solved state fixed while varying one numerical
operation at a time. They do not change the boundary law or smooth the
currents:

* ``source_poisson_check.py`` independently integrates the mean source
  and checks both Green potentials against their Poisson equations,
  separately from the curl-of-gradient identity. For the paired state,
  the weighted source mean is -3.89372684938e-9 and is **not zero**.
  It must be included even at cap probes outside the closed log source.
  Independent 48/128 and 96/256 integration rules agree within 4.2e-21.
  Source orders 32 and 48 and derivative steps 1e-4 and 5e-5 give
  maximum absolute Poisson defects below 9.1e-14 at the tested points.
  These current-potential defects are far too small, after applying
  resistance, to explain electric curls of order 1e-9. The transported
  endpoint-flux source also agrees with provider alpha B0r to about
  2.2e-7 relative at the more sensitive closed probe.
* ``coupled_current_condition_check.py`` independently re-solves the
  nonsymmetric system by block elimination. Compared with the saved
  whole-system solve, the physical boundary-load difference is about
  7.6e-12 in relative dissipation norm. The coefficient difference is
  much larger, 2.6e-5 relative, because some current coordinates nearly
  overlap. Coefficient differences alone would be misleading. This
  checks the linear solve, **not** magnetic energy or continuum closure.
* ``potential_refinement.py`` now reuses the exact recorded polynomial
  and paired-log source fields to refine only the regular potential
  mesh. Exact knot insertion preserves every old scalar and gradient;
  all currents, sheets, loads and both Hall cross directions remain.
  Four to eight local intervals adds 784 coefficients, giving 4728.
  The re-solve takes 156 seconds, without repeating the 81-minute
  source assembly. Its positive symmetric work and 2.49e-15 algebraic
  residual are not acceptance tests. Independent physical checks on
  that exact state show worse lower curls, as recorded below.

Reports are ``paired-poisson-q32-q48.json``, ``paired-solve-check.json``
and ``direct-paired-local8.json``. The last control deliberately holds
the original work rule fixed: it diagnoses spatial representation,
not quadrature convergence of the refined space. Full validation
remains incomplete.

.. list-table:: Local potential refinement does not establish convergence
   :header-rows: 1

   * - Lower curl divided by local |E|/a
     - Paired, four intervals
     - Paired, eight intervals
     - Eight intervals, parent currents fixed
   * - Closed leg 0
     - 0.0490020
     - 0.0613279
     - 0.0615548
   * - Closed leg 1
     - 0.0576590
     - 0.0819187
     - 0.0844792
   * - Cap leg 0
     - 0.0663255
     - 0.100043
     - 0.0864477
   * - Cap leg 1
     - 0.00798667
     - 0.0261302
     - 0.0304125

The eight-interval independent reports are
``direct-paired-local8-closed-s48.json`` and
``direct-paired-local8-cap-s48.json``. Lower current-continuity defects
remain below 3.5e-7 in the corresponding current normalization. Closed
mapping worsens from 0.00320333 to 0.00381475; cap mapping changes from
0.000629607/0.000264596 to 0.000125508/0.000467543. Thus one improved
mapping component must not be called overall convergence.

``potential_block_check.py`` fixes EVERY parent FAC, sheet and upper
potential, re-solving only the lower potential block. The third column
shows that changing the coupled current solution is not the primary
cause of this refinement's deterioration. It reuses the parent's
hash-matched source probes and adds only the directly evaluated change
in free-potential E and curl. An independent l=1 spherical-harmonic
test checks this linear update on both chart orientations.

The refined potential self-work also needs its own quadrature:
``paired-local8-potential-work-check.json`` compares the inherited
four-interval rule with rules split at all eight spline intervals.
Orders 24 and 32 on the split rule agree to 7.12e-12 in matrix norm.
Both differ from the inherited rule by 1.90e-4 in matrix norm, with
maximum normalized entry difference 0.01377 and actual-state dual
equation difference 1.93e-4. The tiny power difference, 4.86e-9
relative, does not measure this equation error.

Changing ONLY that self-work block while retaining its old current
forcing is a diagnostic, not a physically accepted re-solve. It makes
the fixed-current closed curls much worse: 0.563869 and 0.380272.
The result is recorded, not used as a correction. It demonstrates
sensitivity to inconsistent work integration and rules out repairing
one block alone. The next controlled calculation must reintegrate
potential self-work AND current/potential cross-work on the same
knot-resolving rule, with the currents initially fixed. This separates
consistent quadrature error from the remaining spatial approximation
before another full coupled solve. It is not yet established which
of those dominates the original paired-state discrepancy.

The fixed-current report is ``paired-potential-block-check.json``.
None of these controls adds smoothing, drops singular values, changes
the load law, removes FACs/sheets or supplies magnetic-energy evidence.

Consistent fixed-current work, 2026-10-27
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``potential_block_check.py --source-order 32`` now recomputes the
fixed-current forcing directly on the same knot-split rule as the
potential self-work. Only the parent's lower free-potential amplitudes
are zeroed during source evaluation. All FACs, sheets, weighted
transmission liftings, paired log sources and drive remain. Their
physical E samples are checkpointed by longitude and input hashes;
source amplitudes are contracted before integration. The potential
tests use the existing adjoint work operation on those actual fields,
not an interpolated source or the old cross-work matrix.

The first four-worker preparation was killed with exit code 137
before any longitude completed. It supplies no numerical evidence.
Inspection exposed large temporary arrays in endpoint Fourier
evaluation and in Green kernels spanning hundreds of observations.
Those operations now evaluate bounded batches of the SAME nodes and
contractions. Neither the source rule, its order, Fourier modes nor
kernel is changed. Regression tests exercise repeated-angle batches
and compare explicit operators with contracted source fields across
the new batch boundaries.

The bounded preparation completed its first longitude with one worker
in 574.4 seconds, then resumed with four workers. It was stopped after
72/128 longitudes because ten checkpoints contained a nonfinite field
at the closest cap node (angle 7.561869841767122e-7). Its output prefix
is ``paired-consistent-local8-q24-s32-bounded``. The failed checkpoints
are preserved as evidence, not reusable corrected source fields.
No consistent fixed-current result is asserted until its report exists.
This is a lower-boundary diagnostic, not a re-solved coupled trajectory
or a magnetic-energy check. The calculation will compare the inherited
equation, the deliberately inconsistent self-block-only control, and
the fully reintegrated lower equation at the same independent probes.

The single-point reproduction in ``lower-014.npz`` isolates an
arithmetic failure, not a coincident physical source. Among 274432
source nodes, one distinct source and observation become identical
after absolute Cartesian evaluation and normalization. Its retained
chart offsets are (2.22137403e-11, 3.24125926e-16), weight
7.63289482e-27, and correctly differenced unit-sphere chord length
3.26885966e-16. Evaluating log(chord squared) and its gradient at the
rounded zero generated NaNs.

The lower Green integral now retains relative Duffy offsets and reuses
``lower_surface_offset`` to difference the same Chebyshev/Fourier chart
algebraically for nearby same-chart pairs. Scalar and gradient kernels
use that same displacement. The conditioning switch changes arithmetic
only: no source or observation is shifted, no weight or singular source
is removed, and no kernel is softened. Nonfinite electric fields or
components are rejected before saving or reusing a work checkpoint.

``source_coincidence_check.py`` re-evaluates every failed sample with
the exact parent currents, sheets and liftings at source orders 16,
24 and 32. It deliberately retains zero free lower potential, matching
the forcing calculation; it is not a new steady solution. The independent
dipole current-continuity regression at these near-footprint labels
agrees with integrated polar flux to about 7e-11 relative at orders
12--32. This fixes the preparation failure; it does not by itself
explain or remove the earlier finite lower Faraday residual.

The completed ``source-coincidence-check.json`` contains all ten failed
IGRF samples. Every field and source component is now finite. The
largest relative total-E change is 5.981e-9 from order 16 to 32, and
2.224e-12 from order 24 to 32. Both FAC and tied-potential contributions
are retained separately in the report; their respective largest
order-24/32 relative changes are 2.390e-12 and 8.019e-11, so agreement
of their sum is not hiding large cancelling component errors.
The 60-digit evaluation of the
first problematic same-chart chord agrees with its algebraically
differenced double-precision value to 6.814e-12 relative. These are
arithmetic and source-integration checks on fixed currents, not proof
of boundary closure or of the magnetic-energy equation.

The 177 boundary/source/refinement cases (including both sides of the
footprint) and 100 interface/log/workflow cases pass. Ruff and strict
Sphinx checks pass as well. The degree-12 polar-flux convergence test
now starts at order 12: orders 24 and 40 already share its approximately
7e-11 accuracy floor, where strict monotonic improvement is not a
valid requirement. Its accuracy threshold has not been loosened.

The independent closed-side Faraday probe was also repeated with the
corrected arithmetic in
``direct-paired-interface-p12-closed-stable-offset-s48.json``. Its two
normalized curls are 0.0490019979 and 0.0576589905, essentially unchanged
from 0.0490020121 and 0.0576589860. The central electric fields change
by less than 1e-15 relative; the small differentiated change is numerical
noise, not removal of the original Faraday residual. The mapped-field
defect remains 0.0032033342. Thus this was a genuine preparation bug,
but not the explanation for that pre-existing finite discrepancy.

A fresh four-worker consistent-work preparation was started under
``paired-consistent-local8-q24-s32-stable-offset``. Its manifest contains
the corrected source hashes, and none of the earlier checkpoints are
reused. It stopped after eight completed longitudes with an explicit
``OSError: No space left on device`` while writing longitude 9. All
eight complete checkpoints have finite fields. This is a storage
failure, not a new numerical failure. The polar quadrature investigation
below also needs addressing before treating its sources as converged.
This remains a fixed-current lower-equation test, not a coupled
trajectory; its final report does not exist.

Reproduce the failed-point check without changing the old checkpoints::

   python B/source_coincidence_check.py \
       --steady B/direct-paired-interface-p12.npz \
       --parts B/paired-consistent-local8-q24-s32-bounded.parts \
       --output B/source-coincidence-check-new.json

Quadrature efficiency and the polar metric, 2026-10-27
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``quadrature_efficiency.py`` keeps the state, geometry and source
families fixed and separates two controls. Its completed report is
``quadrature-efficiency.json``. That initial investigation changed
rules only inside the diagnostic process. The driver now explicitly
reproduces those historical, pre-polar-panel controls; it does not
silently substitute the new rule described below.

First, at one meridian, integrate every free-potential work moment of
the same actual potential field. The ordinary ``dipole_mu`` rule at
order 24 differs from the endpoint-graded order-48 reference by
1.779e-5 in the work-vector norm. ``endpoint_mu`` at order 24 differs
by 4.498e-10. Its order-16 result is similarly accurate, whereas order
12 differs by 2.547e-7. These are fixed-coordinate work-vector norms,
not an energy-dual norm or a full cross-work convergence certificate.
They justify retaining endpoint grading, but suggest a cheaper order
may suffice after the current and cross terms are independently tested.

Second, at fourteen probes from a corrected source checkpoint, keeping
near triangles at order 32 while using longitude order 16 on the
far rectangles removes 15.5% of source nodes and changes the total
electric field by at most 1.726e-10 relative. Reducing the entire rule
to order 24 instead changes a polar field by 0.2724%. Thus the
near-footprint success of that lower order is not a global certificate.
Far-order tuning is promising, but this one fixed state/meridian does
not establish a safe default for arbitrary source coefficients.

The polar discrepancy is a genuine integration weakness. For a dipole
lower cap, write rho=cos(angle). Then

.. math::

   \sin\theta_I=\sqrt{a/R}\,\rho.

The longitude metric therefore vanishes with rho. The existing
cos-angle transverse scaling handles the quadratic footprint but not
the collapsing longitude circle. Rescaling longitude alone helps but
leaves very elongated triangles spanning from a polar observation
toward distant sources. Subdividing their radial Duffy parameter alone
does not resolve the remaining angular boundary layer.

``polar_quadrature.py`` tests a geometrically motivated alternative:
split the actual source domain into panels at successive doublings of
rho away from the observation, then use each panel's local longitude
scale. The panels cover the complete source domain. Only the panel
containing the observation receives coincident Green-log product
weights; off-panel kernels have no such correction. No source, pole,
physical mode or kernel singularity is removed or softened.

The completed ``polar-quadrature-panels.json`` checks six polar IGRF
points at longitude zero, including both legs. Relative to the new
order-48 rule, the old order-32 and order-64 fields differ by up to
1.487e-3 and 9.094e-5. The new order-24 and order-32 fields differ by
1.092e-11 and 1.304e-13. The new order-24 calculation uses 276480
source nodes versus 917504 for old order 64, and takes about 5.35 s
versus 19.49 s in this local benchmark. This is not a whole-run speedup.

An independent dipole reference uses integrated polar current, not a
Green calculation. Its worst relative current error is 0.1034 with
the old order-32 rule and 0.00685 with old order 64. The panel rule at
orders 16--32 reaches about 6.6e-9. This small remaining discrepancy
is stable with quadrature order and includes geometry interpolation.
Tests also check complete rectangle moments, absence of spurious
off-panel log corrections, and the scalar-potential gradient.

The physical-field representation and endpoint grading are retained.
The polar source-panel correction is now installed in the experimental
``lower_current_potential`` through ``lower_current_rule``; both scalar
and gradient evaluations use it. Closed-chart source quadrature is
unchanged. Failed standard and metric-only controls remain in the
audit driver, not as numerical API options. Its effect on all
boundary-work entries and the earlier Faraday residual is not yet
established. ``polar-quadrature-panels-v2.json`` repeats the six-point
check at longitude 2.5034566458293663, again on both legs. Old order 32
differs by up to 1.510e-3 relative, whereas new orders 24 and 32 differ
from new order 48 by at most 5.678e-12 and 6.170e-14. The analytic
dipole current check again reaches about 6.6e-9. All four candidate
regressions and the two existing endpoint-grading tests passed before
integration. After integration, 184 boundary/source/refinement tests
and 100 interface/logarithmic/workflow tests pass. The seven focused
quadrature tests now exercise the installed rule directly, including
unchanged closed-source weights and sub-ulp footprint displacements.

``polar-quadrature-installed.json`` reruns the six-point longitude-zero
control through the installed implementation. All four panel orders
give exactly the same electric arrays as the tested candidate. The
order-24 and order-32 differences from order 48 remain 1.092e-11 and
1.304e-13, and the independent dipole-current discrepancy remains
6.528e-9 at order 24. This confirms integration of the tested repair,
not boundary closure or a corrected solution.

The disk blocker was cleared by removing an unused July temporary
pack explicitly classified by Git as garbage, plus regenerable
pytest/Ruff caches. About 17.6 GiB was recovered; references, index,
source and scientific evidence were preserved, and Git connectivity
checks passed. The old eight-longitude work preparation remains
stopped. Its checkpoints use the old source rule and must not be
mixed into a corrected assembly. A complete-work comparison and fresh
consistent forcing calculation are still required before re-solving.

Reproduce the historical controls and the installed polar-rule check::

   python B/quadrature_efficiency.py \
       --parent B/direct-paired-interface-p12.npz \
       --refined B/direct-paired-local8.npz \
       --checkpoint B/paired-consistent-local8-q24-s32-stable-offset.parts/lower-000.npz \
       --output B/quadrature-efficiency-new.json
   python B/polar_quadrature.py \
       --parent B/direct-paired-interface-p12.npz \
       --checkpoint B/paired-consistent-local8-q24-s32-stable-offset.parts/lower-000.npz \
       --output B/polar-quadrature-panels-new.json

For the second longitude, use the older preserved ``lower-051.npz``
checkpoint in ``paired-consistent-local8-q24-s32-bounded.parts``.
This driver reads its geometry/probe labels only, not its old electric
field or the failed near-footprint sample; all polar fields are freshly
evaluated from the hash-checked parent state.

The singularity-removing Duffy construction has a standard basis; the
choice of transformed element shapes still matters. See
`Duffy (1982) <https://doi.org/10.1137/0719090>`_ and
`Mousavi and Sukumar (2010) <https://escholarship.org/uc/item/3fk9s522>`_.

Complete-meridian work and refreshed probes, 2026-10-27
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``polar-current-work.json`` checks the installed source rule on all
768 points of the longitude-zero meridian, retaining both regions and
legs. Every physical source coefficient is held fixed; only the free
lower potential is set to zero. The 3146 work moments are

.. math::

   w_i=\int_S (\widehat{\mathbf r}\times\nabla_S\chi_i)
                  \cdot\mathbf E_{\rm fixed}\,dS.

This tests FAC/potential cross-work, not just the action of the
potential self-block or one scalar power. Orders 24 and 32 agree to
1.873e-10 in the fixed-coordinate work-vector norm. Their weighted
electric-field difference is 8.564e-11 relative, and the largest
pointwise relative difference is 2.354e-9. The two calculations took
424 s and 756 s, respectively. The complete fields, components and
work vectors are retained in ``polar-current-work-q24.npz`` and
``polar-current-work-q32.npz``.

Compared with the old source-order-32 checkpoint, the corrected
order-32 work vector changes by only 8.512e-10 relative. The local
polar field correction is real, but this complete-meridian result
does not establish it as the explanation for the large Faraday
residual. These coordinate norms are not global energy-dual bounds;
the consistent re-solve still has to test the actual response.

``direct-paired-interface-p12-polar-rule-s48.json`` refreshes independent
boundary, current-continuity and mapping probes using the installed
rule at source order 48. The closed-side normalized curls remain
0.0490019979 and 0.0576589905 at longitude 2.7. Their normalized
current-continuity defects are 1.003e-6 and 6.480e-7. Additional cap
probes at longitude 2.7 give lower normalized curls 0.0140514 and
0.00201642. These are NOT the older longitude-0.7 cap probes and
must not be presented as an improvement at the same location.
The full new probe report took 849 s. None of these nonzero curls
has been eliminated by the local quadrature repair.

The re-solve driver now checks the saved probe evaluation's source
hashes, not merely its state hash. A deliberately supplied old-rule
report was rejected before preparation. Checkpoint provenance also
includes the shared geometry/work implementation. This prevents a
new potential from being assessed by adding it to stale source E.
All 24 targeted quadrature/refinement tests, Ruff checks and formatting
checks pass after these audit changes.

Fresh preparation is running under
``paired-consistent-local8-q24-s32-polar-panels`` with four workers,
128 longitudes, outer order 24 and source order 32. The input manifest
is new; no old-rule checkpoint is reused. Its first four longitudes
have started, but its final report and corrected lower potential do
not yet exist. After preparation it will solve the consistent lower
equation with currents fixed. This remains an error-isolation control,
not a coupled dynamic trajectory or a magnetic-energy acceptance.

Reproduce the completed meridian check::

   python B/quadrature_efficiency.py --current-work \
       --parent B/direct-paired-interface-p12.npz \
       --refined B/direct-paired-local8.npz \
       --checkpoint B/paired-consistent-local8-q24-s32-stable-offset.parts/lower-000.npz \
       --output B/polar-current-work-new.json

The running preparation can be resumed with its exact inputs::

   python B/potential_block_check.py \
       --parent B/direct-paired-interface-p12.npz \
       --refined B/direct-paired-local8.npz \
       --probes B/direct-paired-interface-p12-polar-rule-s48.json \
       --source-order 32 --workers 4 \
       --output B/paired-consistent-local8-q24-s32-polar-panels.json
Those references motivate the transformations, not validation of this
particular IGRF discretization.

Reproduce the error isolation from the repository root, substituting
the audit-directory prefix for B and using fresh output names::

   python B/source_poisson_check.py --steady B/direct-paired-interface-p12.npz \
       --output B/poisson-check-new.json
   python B/potential_refinement.py --steady B/direct-paired-interface-p12.npz \
       --intervals 8 --source-parts B/direct-p12-m12-q24-n128-s32-centred-sheet.parts \
       --log-parts B/direct-paired-interface-p12.parts --output B/local8-new.npz
   python B/potential_block_check.py --parent B/direct-paired-interface-p12.npz \
       --refined B/local8-new.npz \
       --probes B/direct-paired-interface-p12-closed-s48.json \
                B/direct-paired-interface-p12-cap-s48.json \
       --source-order 32 --workers 1 --output B/potential-block-check-new.json

Reproduce the two steady controls with fresh output paths::

   python interface_balance.py --steady PARENT.npz --output REGULAR.npz
   python interface_balance.py --steady PARENT.npz --parts PARENT.parts \
       --workers 4 --output PAIRED.npz

Here PARENT is the fine ``direct-p12-m12-q24-n128-s32-centred-sheet``
assembly. All paths are relative to this audit directory. After a solve,
run ``steady_check.py`` on that exact output. Neither the old trajectory
nor a small algebraic residual substitutes for its physical checks.

Actual approximation spaces
---------------------------

The fine direct steady state does not have one universal ``degree``.
The following are the spaces actually retained in
``direct-p12-m12-q24-n128-s32-centred-sheet.npz``:

.. list-table:: Spatial approximation, separate from integration accuracy
   :header-rows: 1

   * - Quantity
     - Retained representation
   * - Closed-line FAC amplitude
     - Transverse Legendre degree 5; Fourier order 20
   * - Cap FAC amplitude
     - Bounded transverse enrichment through degree 12; Fourier order 12,
       alongside the base grazing-residue family
   * - Separating sheets
     - Fourier order 12; transport along the field is a physical constraint,
       not an independently truncated polynomial
   * - Lower free potential
     - Global SH degree 32 and degree-5 regional splines on four intervals,
       Fourier order 24, explicit logarithmic terms and shared interface traces
   * - Upper free potential
     - Global SH degree 16 and regional radial order 10, Fourier order 12
   * - Traced geometry
     - Angular preparation degree 24, along-line degree 16 and 56 periodic
       longitude samples; endpoint constraints add angular coefficients
   * - Background magnetic field
     - The supplied IGRF13 field, degree 13; not a tunable projection of
       the perturbation

The raw ``current_degree=24`` metadata is the size of a padded common
array layout inherited from the larger cap trial. Zero rows select the
actual spaces above. It does **not** mean that the closed FAC is degree
24. The cubic base current coordinates are likewise not the complete
current space: the closed and bounded-cap enrichments supplement them.

Green evaluation of the lower current field has no additional spherical
harmonic cutoff or scalar interpolant. Source order 32 and work orders
24/48 with 128 longitudes are integration rules, not extra physical
modes. Source-order-48/64 diagnostic evaluations do not increase the
spatial trial space. Conversely, refining an approximation space requires
re-solving the coupled problem, not merely evaluating an existing state
more accurately. No matching complete energy representation or dynamic
trajectory exists for this new direct trial yet.

The closed FAC, local lower potentials, upper potential and sheet Fourier
spaces therefore still need their own convergence checks. A common
coefficient layout helps reuse; forcing all physical quantities into one
identical basis would not by itself make their different interface
regularities or differential relations consistent.

The 4091 unknown coefficients comprise 2558 lower free potentials,
588 upper free potentials and 945 transported current/sheet coordinates.
They describe one magnetic field, not independent electric, magnetic and
fluid models. Geometry and quadrature orders add no evolving unknowns.
The present mixture of orders is an experimental specification, not a
recommended collection of user-facing controls.

There is also a difference of function family, not merely order: the
free potential includes logarithmic interface functions, whereas the
closed FACs in this canonical direct trial are polynomial-only. Near a
footprint, a potential term proportional to s^2 log(abs(s)), with
dimensionless transverse distance s, has a continuous first derivative
but logarithmic second derivative. Such a term permits nonsmooth
interface curvature without spreading the interface over a numerical
width. Its amplitude is solved, not prescribed. It must still balance
the other current/potential contributions in steady Faraday, and the
magnetic rate in dynamics. Its mere inclusion proves neither that it
is required nor that this trial has the matching source functions.

Direct-source representation, 2026-10-26
---------------------------------------

The new assembly path removes the lower scalar interpolant from the
definition of the magnetic trial. FACs and separating sheets define
the surface Green potential psi and its gradient directly:

.. math::

   -\Delta_S\psi=j_r,\qquad
   K=\nabla_S\psi+n\times\nabla_S\chi.

The first relation includes the sheet endpoint sources as distributions.
The transmission potential chi uses the existing physically weighted
source integral. It is not another FAC or an independent fitted scalar.
Free potentials and both boundary laws are unchanged. No FAC is
redefined by differentiating a surrogate potential.

``work.py --steady STATE`` now assembles BOTH boundary loads from the
Green fields at their actual integration points. Source samples are
checkpointed by longitude, with a source-code/input manifest, and
reused when resuming that same assembly. They do not interpolate the
field between nodes. ``sources.lower_scalar_fields`` also evaluates
contracted state/rate batches without materializing the full map.
The returned boundary matrices can be reused during evolution; direct
integration is preparation work, not an extra operation every time step.

New states carry ``lower_source_representation="direct-green"``.
Boundary, interface, circulation and weak checks use that representation
automatically. Old scalar-source readers reject it explicitly, rather
than constructing a different field for an energy calculation. The new
solve retains only the declared trial: no previous scalar maps, H,
trajectory or boundary matrix is inherited. The older --lower/--upper
assembly remains only to reproduce the interpolated-source controls.

This also exposed an avoidable preparation cost. For a representative
Green contraction with dimensions (2 probes, 10000 integration points,
2 legs, 4 scalar/vector components, 1025 raw profiles, 945 states),
NumPy's greedy order estimates 3.905e10 operations and a 1.89e7-element
intermediate. Its small four-operand optimal search gives 3.592e8
operations and a 1.60e5-element intermediate, integrating raw moments
before the full state map. The scalar logarithmic correction uses the
same optimal strategy. Each region also omits exactly zero padding in
the common radial/Fourier storage layout; no tolerance or rank cutoff
is introduced. Tests check full-map/batch equivalence, zero padding,
and retention of a 1e-20 high-degree source.

Actual preparation is still substantial. On the p12/m12 trial, one
longitude with 128 lower work points and 945 currents took 86.34 s
after fixing contraction order, and 70.42 s after removing zero padding.
Both used source order 32, lower work order 8 on four intervals and
64 longitudes. These are single-batch measurements, not an end-to-end
speedup or a runtime guarantee. The earlier greedy batch was interrupted;
no wall-time speedup ratio is claimed from that incomplete measurement.

``direct-green-tests.xml`` records 351 focused passing tests. They
include an independent dipole solution
psi=cos(theta)/a for j=B0, direct work/Hall signs, and reuse of cached
quadrature fields without creating an interpolant. A fresh direct
check of the OLD p24 state is recorded in
``direct-green-contraction-check48.json``. Its two closed near-footprint
current defects are 1.71e-5 and 6.84e-6 (local current/radius units),
consistent with the earlier independent check. Its electric curls
remain 31.510 and 10.673: changing evaluation does not re-solve a state
assembled with inaccurate fields.

**The direct-source path has completed its first re-solves, but they
are not accepted.** There is no new trajectory or energy validation.
Source/work quadrature and trial-space
convergence remain necessary; removing the interpolant does not make
finite quadrature exact. The current first comparison assembles degree
24 once, then extracts nested spaces with identical work quadrature.
The largest system failed its positivity check; degree 9 and 12 were
re-solved from the completed assembly, not from a failed parent state.
Source preparation can use bounded parallel
longitude batches; work is still accumulated in the same serial order.
From the repository root with the usual project PYTHONPATH::

   audit=docs/validation/igrf_interface_transmission_2026-10-24
   python "$audit/work.py" --steady "$audit/ladder-m12-w24-p24-m12.npz" \
       --lower-order 8 --upper-order 32 --longitudes 64 \
       --source-order 32 --workers 4 \
       --output "$audit/direct-p24-m12-q8-n64-s32-stable-sheet.npz"
   python "$audit/cap_ladder.py" \
       --steady "$audit/ladder-m12-w24-p24-m12.npz" \
       --assembled-work "$audit/direct-p24-m12-q8-n64-s32-stable-sheet.work.npz" \
       --degrees 9 12 --longitude-degree 12 --solve-only \
       --output-prefix "$audit/direct-ladder-stable-sheet-q8-n64-s32"

``--solve-only`` explicitly postpones the independent checks; saved
states remain marked unvalidated. First repeat the original cap probe
(angle 0.00375, longitude 0.7, both legs) and the worst closed probe
(angle 1.5670463267948967, longitude 2.7, both legs), with independently
increased source order 48. Then refine source and work quadrature and
broaden the probe set before interpreting approximation convergence.
The initial order-8 work rule is not a quadrature-accuracy certificate.
The first command deliberately stops on the unresolved largest-space
positivity check after saving its complete work matrix. The second
checks positivity separately and re-solves the requested smaller spaces.
The independent results from those re-solves are recorded below.

Sheet-kernel precision blocker
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The first direct assembly stopped before producing a state. An isolated
repeat at longitude index 12 (12*pi/32 radians), using the identical
128 lower work points, exhausted 507045 sheet-integrand evaluations
without reaching the requested relative tolerance 2e-8. This failure
must not be counted as a failed boundary solve or a physical residual.
The source volume integration had completed; the adaptive line-source
integral was the blocker.

The footprint kernel used squared chord length, but still subtracted
independently rounded source/observation directions at every adaptive
node. For nearly coincident points, this makes the integrand noisy.
The corrected evaluation anchors the Fourier curve at each observation
longitude. It computes its direction increment with ``expm1`` and the
exact normalized-vector identity

.. math::

   \delta r = \frac{\delta u\cdot(2u_0+\delta u)}{r+r_0},\qquad
   \delta n = \frac{\delta u-n_0\delta r}{r},\qquad
   r=|u_0+\delta u|.

The fixed anchor-to-observation displacement retains the supplied
observation point. There is no tangent-plane replacement, smoothing,
singularity cutoff, moved point or relaxed quadrature tolerance.
The same scalar Green function and its gradient use this displacement.
The isolated sheet integral now converges in 2562 evaluations, with
reported absolute error 8.31e-10. That is a quadrature estimator, not
a proof of the complete model's accuracy or a full-run speedup.
Across the 13 longitude batches completed by both implementations,
the relative RMS changes are 1.39e-10 for current gradients and
2.71e-10 for lifting gradients; scalar values agree at about 2e-16.
These compare identical points and source coordinates. They support
equivalence where the older quadrature succeeded, not convergence of
the new boundary solve. The corrected assembly also passed the formerly
failing longitude index 12.

Additional tests use the analytic current of two dipole rings, on
both sides only a few nanoradii from a footprint, and independently
integrated degree-12/24 dipole cap fluxes. Existing scalar-gradient,
weighted-transmission and full-map/contracted-field comparisons remain.
``stable-sheet-tests.xml`` records 361 passing focused tests after the
correction (three JUnit ``record_property`` format warnings, no numerical
warnings). Ruff and the strict Sphinx build also pass.
The new full assembly uses the output stem
``direct-p24-m12-q8-n64-s32-stable-sheet``; it did not reuse checkpoints
from the failed, differently hashed implementation. Neither run
supplies an accepted trajectory or magnetic-energy validation.

The finer order-24 rule subsequently exposed a second precision issue
at longitude zero: a periodic copy of the narrow peak remained near
2*pi, where absolute-longitude rounding defeated adaptation. The
unchanged seam integral converged immediately when tested on [-pi,pi].
The implementation now evaluates each observation's periodic integral
in its own offset longitude, v=probe_v+delta_v, with delta_v in
[-pi,pi]. Geometry and source Fourier phases are advanced from the
anchor multiplicatively. This centres every peak at zero without
subtracting absolute longitudes, moving a point, or changing tolerance.
All observations still see the same physical source distribution.

On the actual fine-grid work points at longitude indices 0, 1, 50 and
127, the current sheet integrals converge in 3738 evaluations and the
weighted transmission integrals in 3570--3612 evaluations. These
isolated integrals take approximately 1.3--2.1 seconds each. Analytic
ring tests now cover both the seam and a nonzero longitude, including
separations of a few 1e-12 radii. The intermediate ``stable-sheet``
fine preparation stopped without producing a state; the current full
run has stem ``direct-p12-m12-q24-n128-s32-centred-sheet`` and a new
manifest. Its completion and independent equations remain pending.
``centred-sheet-tests.xml`` records 364 passing focused tests with no
warnings after this correction. The restarted full preparation has
passed its formerly failing longitude-zero batch. This is preparation
progress, not a new solved or validated state.

First direct re-solves: rejected coarse work quadrature
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``direct-ladder-stable-sheet-q8-n64-s32-p9-m12`` and ``p12-m12``
are actual new steady solutions. The matching ``-cap-s48.json`` and
``-closed-s48.json`` files evaluate their equations independently with
source order 48. The cap probe is angle 0.00375, longitude 0.7; the
closed probe is angle 1.5670463267948967, longitude 2.7.

.. list-table:: Same-probe results, not an accepted convergence sequence
   :header-rows: 1

   * - Cap degree
     - Cap mapping, leg 0
     - Closed mapping
     - Closed lower curl, legs 0 / 1
   * - 9
     - 0.65118%
     - 21.8531%
     - 235.874 / 356.718
   * - 12
     - 0.95296%
     - 21.7606%
     - 235.126 / 356.668

Curl is normalized by local |E|/a, not a percentage. Degree 12's
closed current defects are 2.05e-5 and 1.21e-5 in local |K|/a units,
and its algebraic solve residual is 3.26e-15. Thus good current
continuity and a tiny algebraic residual do not repair an underintegrated
electric equation. Changing to diagonally equilibrated linear solves
changes the physical dissipation norm by only 4.61e-11 (degree 9) and
7.78e-10 (degree 12); it does not explain these large discrepancies.

The lower potential-only block isolates the work error without any
Green source fields: the coarse rule has a relative Frobenius discrepancy
of 6.41%, with individual diagonal errors up to 16.24%, relative to the
previous finer integration of the SAME potential space. The upper
potential block changes by 1.12e-4 relatively; forcing by 2.88e-9.
``potential_quadrature.py`` now checks this inexpensive prerequisite
before another full source preparation. Its results in
``direct-potential-quadrature.json`` and
``direct-potential-quadrature-n96.json`` are:

.. list-table:: Lower potential work relative to the finer reference
   :header-rows: 1

   * - Order per interval / longitudes
     - Relative Frobenius discrepancy
     - Maximum normalized entry discrepancy
   * - 16 / 64
     - 1.983e-2
     - 1.575e-1
   * - 16 / 128
     - 2.631e-5
     - 7.632e-4
   * - 24 / 96
     - 1.158e-5
     - 4.384e-5
   * - 24 / 128
     - 1.300e-8
     - 5.989e-8

These are integration refinements, not extra physical modes. They do
not yet certify FAC or cross-work accuracy. The fresh whole-system
run uses lower order 24, upper order 48, 128 longitudes and source
order 32, with output ``direct-p12-m12-q24-n128-s32-centred-sheet.npz``.
No old matrix blocks are patched into that run.

There is a distinct conditioning limit in the higher current spaces.
The smallest diagonally scaled symmetric-work eigenvalues are about
3.96e-10 (degree 9), 4.72e-12 (12), and roundoff-scale by degrees
18--24; the largest degree-24 eigenvalue is about 47.4. Cholesky fails
at degree 24. Direct evaluation of three small-eigenvalue directions
gives positive physical dissipation around 1.8--1.9e-15, even though
their current-coordinate norms are around 20. Their bounded cap-source
numerators are only order 1e-5. The source coordinate map itself is
full rank (singular values 0.203 to 4.917). This points to physical
current-basis scaling, especially its polar envelopes, rather than
negative boundary resistance. A well-conditioned change of current
coordinates is still needed before claiming a degree-24 refinement;
no mode cutoff, artificial dissipation or regularization was applied.

Completed fine re-solve, 2026-10-26
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``direct-p12-m12-q24-n128-s32-centred-sheet.npz`` completed both boundary
assemblies and the 4091-coordinate steady solve in 9041 seconds. Its
SHA256 is ``613e347aaeff8d77e6e7eaf4c0b3427f8005cc45f74c1fede227ab968c8f31eb``.
The scaled symmetric work passes Cholesky, and the relative algebraic
residual is 2.057e-15. Neither number establishes physical convergence.

The first independent checks use source order 48 (assembly used 32),
the same diagnostic step 5e-5, and the exact cap/closed probes used for
the coarse p12 state. Reports are the same output stem followed by
``-cap-s48.json`` and ``-closed-s48.json``. No physical mode, boundary
law or interface condition changes between these two p12 solves.

.. list-table:: Endpoint electric mapping errors at identical probes
   :header-rows: 1

   * - Path
     - Coarse work rule
     - Fine work rule
   * - Cap, leg 0 (angle 0.00375, longitude 0.7)
     - 0.95296%
     - 0.032845%
   * - Cap, leg 1 (angle 0.00375, longitude 0.7)
     - 0.87638%
     - 0.051138%
   * - Closed (angle 1.5670463268, longitude 2.7)
     - 21.7606%
     - 0.299784%

The lower closed curl residuals, normalized by local :math:`|E|/a`, fall from
235.126/356.668 to 0.179560/0.288232. The lower cap values fall from
11.4678/28.4322 to 0.082836/0.021329. These are curl residuals in the
stated normalization, not percentages of electric-field error. Their
steady target remains zero. The upper cap residuals are
0.001714/0.001126. Across these probes, the normalized current-continuity
defects are at most 3.94e-6, and the constructed ideality condition
holds to about 2e-15 relative.

This is strong controlled evidence that work underintegration caused
a large part of the coarse-state failure. It does not establish that
all residuals have that cause, or that the model is fully validated.
Source-order 64 checks at diagnostic steps 1e-4 and 5e-5 are complete
in ``-cap-s64-steps.json`` and ``-closed-s64-steps.json``. At the smaller
step, increasing source order from 48 to 64 changes the lower raw curls
by only about 1.6e-7--1.4e-6 relative. Halving the step changes the
closed curls by about 1.2e-5 relative. Their nonzero residuals are thus
not explained by noise in these diagnostic derivatives. The much smaller
upper curls still change by about 0.9--1.9% relative with source order.
These controls concern the stated probes, not every integration node.
Independent work tests, broader boundary/interface probes, and a matching
energy/dynamic trajectory remain necessary.

Additional spatial tests on the fine steady state
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``direct-fine-potential-space-dual.json`` tests the unchanged fine state
on all 128 saved longitude batches. It adds closed-belt potential knots
at 0.875 and 0.9375, with Fourier order 24 on both legs, and uses the
450 bounded-cap Green scalars as additional DF potential tests. Those
scalars do not add FACs to the state. Their gradients are already in
the saved source maps, so this control completes in 46.7 seconds without
repeating the source integration. No physical equation or state changes.

The retained potential moments cancel to 1.28e-15 in the reported
individual-test normalization. The new knot and cap-scalar indicators
are 5.12e-7 and 2.93e-9. These are work residuals, **not** percentages of
electric-field error. Raw additional functions can overlap strongly
with retained ones. The knot test therefore also subtracts that overlap
in the physical Pedersen metric:

.. math::

   C=G_{pp}^{-1}G_{pt},\qquad
   G_{\rm new}=G_{tt}-G_{tp}C,\qquad
   r_{\rm new}=r_t-C^Tr_p.

All test directions are retained. The computed new metric is positive;
no eigenvalue clipping, rank cutoff or regularization is used. Its
finite-space dual work, normalized by the square root of the total lower
dissipation, is 6.05e-6. This measure is invariant under invertible test
coordinate changes. It is not a bound on untested directions, local
Faraday curl, or interface residuals. The fields and integration points
are the assembly's own, so the test does not independently certify
quadrature accuracy either.

The corresponding recipe is::

   audit=docs/validation/igrf_interface_transmission_2026-10-24
   state="$audit/direct-p12-m12-q24-n128-s32-centred-sheet"
   python "$audit/work_residual.py" --steady "$state.npz" \
       --parts "$state.parts" --closed-knots 0.875 0.9375 \
       --output "$audit/new-potential-space-check.json"

``work_residual.py`` can also integrate closed FAC tests with
``--closed-current-degrees 5 6 8 --current-source-order 32 --workers 4``.
Each degree includes Fourier modes 1, cos(v), sin(v). The degree-5
directions are retained controls; degree 6 and 8 probe the low-order
closed FAC space. Both endpoints carry the same alpha, so these tests
have exactly balanced current and need no new sheet or upper load.
The electric field remains the complete saved solution. This is a
fixed-state necessary-equation check, not a refined solve.

``direct-fine-closed-fac-space-tests.json`` completed that nine-direction
check in 808 seconds. All three retained degree-5 tests close within
2.63e-14 in the individual-test normalization. The largest degree-6/8
indicator is 5.62e-8. These particular global tests do not reveal a large
omitted smooth, low-Fourier closed-current component. They do not cover
every Fourier mode, logarithmic FACs, localized interface tests, or
independent work quadrature; they are not evidence that the remaining
pointwise Faraday defect is harmless.

``direct-fine-broader-probes-s48.json`` independently evaluates the same
state at longitude 2.7. Closed angles 0.8, 1.3 and 1.54 give mapping
errors 0.00131%, 0.0412% and 0.288%, respectively. The two closed curl
residuals grow from 0.000286/0.000618 to 0.00231/0.00397 and
0.0722/0.1120 as the probes approach the separating surface. Cap angles
0.03 and 0.4 give mapping errors between 0.00793% and 0.0315% on the two
legs. These results support a localized accuracy problem; they do not
replace refinement of the coupled interface representation.

The direct-state logarithmic audit is now also complete in
``direct-fine-closed-log-curvature.json``. ``faraday_scale_check.py``
now uses the direct state's Green fields instead of trying to recreate
the removed source interpolant; its source integration order is explicit.
At longitude 2.7, halving the closed chart distance from 0.0075 to
0.00375 increases the two normalized curls from 0.1441/0.2300 to
0.1796/0.2882. The measured curl slopes versus logarithm of physical
distance are 2.40194e-9 and 3.51133e-9. The free potential's analytic
logarithmic curvature predicts 2.40207e-9 and 3.51637e-9, agreeing within
about 0.006% and 0.15%. Both diagnostic stencils retain this result.

Thus the remaining near-footprint growth on this fine direct state has
a specific represented source: the logarithmic potential curvature is
not cancelled by the other fields. This is not evidence for a permissible
nonzero steady Faraday curl. It requires a coupled interface-asymptotic
check of the current and potential trial, including whether logarithmic
FACs or vanishing potential coefficients supply the required balance.
Neither deleting the potential functions nor increasing all polynomial
orders is justified by this fixed-state result alone. No such coefficient
constraint, source enrichment or re-solve has yet been applied to this
direct state, and no new dynamic/energy acceptance is claimed.

An independent Green-evaluation timing pilot with four longitudes took
250 seconds. ``direct-fine-weak-timing-only-v4.json`` is only that timing
measurement: four longitudes cannot integrate the retained Fourier
families. Its large work residual is not a model-validation result.
The optional ``--no-weak-cap-tests`` avoids computing an additional
diagnostic family; it never removes physical currents from the state.

Fixed-state equation diagnosis, 2026-10-26
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The large potential-block quadrature discrepancy identifies a real
error, but does **not** establish the cause of the entire electric
mismatch. The following controls keep the coarse direct p12 solution
fixed (SHA256 ``ecf921337bf8808b5ad98067ce6c243a92b5a42c846323796593c93e5ccd5f07``).
They neither accept that solution nor change any physical mode.

First, contracting all 64 original lower source checkpoints reproduces
the solved potential rows. Separately accumulated FAC, transmission
and free-potential moments cancel to 2.07e-14 relative to the
free-potential moment norm; the difference from the saved matrix action
is 6.18e-15. This is an assembly/bookkeeping check at identical nodes,
**not** an independent integration or physical-convergence certificate.
It excludes a large current-column or contraction mismatch in this
part of the diagnostic.

Second, ``potential_quadrature.py --state STATE`` measures integration
error on the actual free-potential field, not just a matrix norm.
With the finer reference form G=sym(Dpp), it reports

.. math::

   r=(D_{pp}^{(q)}-D_{pp}^{\rm ref})a_p,\qquad
   \epsilon_{\rm eq}=\sqrt{\frac{r^T G^{-1}r}{a_p^TG a_p}},\qquad
   \epsilon_{\rm power}=\frac{a_p^Tr}{a_p^TG a_p}.

These quantities are invariant under invertible potential-coordinate
changes. They measure this one contribution, not the full coupled
equation error. ``potential-action-quadrature.json`` records:

.. list-table:: Fixed-field integration errors relative to the finer reference
   :header-rows: 1

   * - Order / longitudes
     - Signed relative power error
     - Relative dual equation error
   * - 8 / 64
     - 5.007e-5
     - 7.445e-3
   * - 16 / 64
     - -1.808e-7
     - 4.995e-4
   * - 16 / 128
     - 1.058e-7
     - 3.566e-5
   * - 24 / 128
     - 3.640e-12
     - 3.395e-9

Thus a potential power discrepancy of only 0.005% conceals a 0.745%
dual equation discrepancy. Total energy alone is not a sufficient
electrical test. A unit test also verifies that a purely skew work
error can change the equations while leaving power exactly unchanged.

A deliberately incomplete sensitivity calculation holds FAC amplitudes
and their OLD mixed work fixed, and solves only
``Dpp_ref @ a_new = Dpp_coarse @ a_old``. This changes the potential
field by 0.744% in its dissipation norm, but does not systematically
improve its curl: the worst closed probe's two free-potential curls
change from (-2.466e-5, -2.634e-5) to (-3.173e-5, -2.440e-5).
This is a negative diagnostic result, not a new physical solution.
No such patched state is saved or used for validation.

Third, ``work_residual.py`` compares complete physical fields from the
coarse/fine source checkpoints at the SAME longitudes. It contracts the
unchanged state before taking work moments, retains signed FAC,
transmission and potential contributions, and divides out the different
longitude weights. Source order remains 32. The manifest records the
older versus centred sheet-kernel implementations; their independent
agreement controls are described above.
``radial-work-residual-q8-q24.json`` checks longitudes
0, 0.5890486, 1.1780972 and 1.5707963 radians. Radial refinement changes
the individual FAC moment vectors by 0.13--0.49% and free-potential
vectors by 0.25--0.44%, using the recorded diagonal test normalization.
Those are partial-longitude work errors, not pointwise E errors or
complete spherical residuals. Mixed FAC/potential work needs accurate
integration too; the potential-only control cannot stand in for it.

The decisive sequence remains:

1. Finish the whole-system fine reassembly and re-solve, without patched
   blocks, discarded directions or changed loads.
2. Reintegrate individual retained equations on independent rules and
   repeat the identical local Faraday/mapping/current probes.
3. If retained equations converge but local or additional independent
   tests fail, target the approximation space and interface conditions,
   rather than calling it another work-quadrature failure. Higher FAC
   degree must first have adequately conditioned physical coordinates.
4. Only then assemble matching magnetic energy and test the dynamics,
   boundary mapping and ribbons on that same trajectory.

The new diagnostic/unit checks pass 57 NumPy/fallback tests, recorded
in ``work-diagnostic-tests.xml``. No dynamics or full-model acceptance
is inferred from them.

Coordinated approximation-space study, 2026-10-26
------------------------------------------------

The earlier p6/p9 controls were low-to-moderate FAC approximation
orders. Large Green quadrature orders, magnetic reconstruction cutoffs
and total coordinate counts did not make that FAC space richer. They
must not be cited as evidence that ordinary higher-order approximation
has been exhausted.

The new cap ladder uses p9, p12, p18 and p24 with Fourier degree 12,
plus a Fourier-8 control. ``cap_ladder.py`` extracts complete balanced
current coordinates from one common boundary assembly and re-solves
all retained coefficients. It never restricts individual pieces of a
current's mean subtraction. Every case has identical physical probes
on both cap and closed sides, including the original 4.31% location.
Quadrature refinement and fresh Green evaluation remain separate
numerical-accuracy controls, not extra points in this p-convergence
ladder. The closed polynomial family remains p5/m20 in this first
cap-focused ladder; it is not a complete global convergence study.

``potential_refinement.py`` supplies the corresponding lower-potential
mesh control, using exact B-spline knot insertion from four to eight
intervals on all four charts. It retains old SH/regional potentials,
shared value/slope traces and logarithmic shapes. No FAC, sheet,
boundary load or upper continuation law changes. The saved state uses
the existing canonical potential/current ordering; no new evaluation
object or special coefficient tail is introduced.

An initial unconditioned mesh assembly lost positive definiteness:
fine splines nearly duplicate combinations of retained SH and regional
functions. That solve was rejected and no candidate state was saved.
Subtracting only the retained overlap and reintegrating was also
insufficient: the added fields remain nearly dependent among themselves.
The driver now uses QR on sampled physical sheet-current fields,
retains every column, and normalizes the added independent fields
before integrating work. The added QR block has condition 6.50e10;
forming its normal matrix would square that condition. This quantifies
a real redundancy problem in the mixed SH/spline representation.
The QR sample norm defines coordinates, not the physical equations or
validation residual. No mode is removed and no diagonal shift is
added. Positivity must still pass before a candidate is saved; separate
coordinate/work checkpoints are diagnostics, not accepted states.
This is a numerical coordinate control, not physical validation.

``coordinated-ladder-tests.xml`` records 295 focused passing tests,
including degree-24 current embeddings, complete fine-spline spans,
unchanged scalar values/gradients, exact overlap subtraction and an
independent high-degree scalar-curvature refinement test.
The unconditioned versus conditioned assembly and the new fixed-probe
results must be distinguished from all older energy histories.

Completed larger-space results
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The following re-solves all use Fourier degree 12, the same work
assembly and the same lower-source grid (24 nodes per chart axis,
128 longitudes). The mapping probe is the original cap angle 0.00375,
longitude 0.7, leg 0. The current defect is the maximum on the fixed
lower-boundary probe set, normalized by local current divided by
radius. It is NOT a percentage.

.. list-table:: Larger FAC spaces expose a source-accuracy limit
   :header-rows: 1

   * - Cap transverse degree
     - Mapping error
     - Lower radius-scaled electric curl at the mapping probe
     - Maximum lower current-continuity defect
   * - 9
     - 0.46454%
     - 0.51013
     - 3.71e-5
   * - 12
     - 0.097706%
     - 0.016486
     - 3.67e-5
   * - 18
     - 0.29573%
     - 0.95640
     - 0.087601
   * - 24
     - 4.07093%
     - 70.104
     - 65.126

These are ``ladder-m12-w24-p{9,12,18,24}-m12.npz`` and their
``-boundaries.json`` reports. The Fourier-8 degree-9 control gives
0.79757% mapping error with the same source preparation. More FAC
freedom initially helps substantially, but this is NOT a converged
sequence: the common scalar reconstruction becomes inaccurate as the
current space grows. Other probes do not all improve at degree 12.
The degree-24 raw current Schur condition is also 2.78e14; a small
algebraic residual cannot establish field accuracy.

Coordinated potential refinement was also re-solved, not merely
evaluated: four to eight spline intervals adds 784 lower potentials.
For p9/m8, mapping changes from 0.79589% to 0.80208%, while the selected
curl falls from 0.53967 to 0.36805. Work orders 16 and 24 give mapping
ratios differing by 4.20e-10 and relative coefficient change 4.74e-9.
The normalized added Schur condition is about 104. For p24/m12, the
same potential refinement leaves mapping at 2.48955%, curl at 72.590
and maximum lower current defect at 71.507. Thus more lower potentials
alone do not repair the inaccurate current-source representation.
These are ``cap-p9-m8-potential8-qr-w{16,24}.npz`` and
``cap-p24-m12-potential8-qr-w24.npz`` with their own boundary reports.

The decisive source check keeps the degree-24 ladder state fixed and
replaces stored lower-scalar interpolation by fresh Green evaluation.
At closed angle 1.5670463267948966, longitude 2.7, leg 0, the normalized
current-continuity defect falls from 65.126 to 1.68e-5. On leg 1 it
falls from 35.978 to 7.23e-6. See
``ladder-m12-w24-p24-m12-closed-direct48.json``. This directly identifies
a severe source-reconstruction error, not a failure of transported FAC
continuity in the underlying Green construction. The electric curl
nevertheless remains 31.510 and 10.673 at those two probes: reevaluating
the existing state cannot repair the inaccurate operators used to
solve it. A fresh assembly and re-solve are required. The independent
degree-18 cap check likewise retains a nonzero curl near 0.956; this
is not merely a plotting error.

A manufactured scalar confirms the interpolation mechanism without
geometry, loads or a solve: differentiate the local Hermite interpolant
of Legendre P24 with exact nodal values and slopes. Relative L2
curvature errors on 1001 points are 5.05e-2, 1.46e-4, 1.61e-6 and
2.86e-8 for 24, 48, 72 and 96 nodes. The local pieces have degree at
most 11; counting source nodes as if this were one global polynomial
would give a false resolution estimate. This test does not establish
how many nodes the physical Green scalar needs.

The next gate is therefore a refined lower-source reconstruction of
the SAME physical trial, followed by boundary-work reassembly,
re-solving and direct fixed-probe comparison. Source uncertainty must
be reduced before increasing the FAC trial again. This is a numerical
representation change, not permission to alter current continuity,
remove sheets, impose extra electric continuity, regularize the solve
or reinterpret an older energy trajectory as validation. No new H or
dynamic energy claim is made for this ladder.

A direct lower-source check used unit bounded-cap p9/p12/p18/p24,
m0 columns and the p24/m12 cosine/sine columns on leg 0, at
(angle,longitude)=(0.00375,0.7) and (0.4,2.7). Source order 32 to 48
changed their independently integrated gradients by at most 1.75e-9
relative; 48 to 64 changed them by at most 1.26e-12. This supports the
high-degree source quadrature at those points, not the lower scalar
interpolation, the upper sources, or an error bound on a solved state.
The analogous upper test distinguishes source legs: same-leg fields
change by at most 3.75e-10 from order 32 to 48, but opposite-leg fields
near grazing change by up to 9.57e-4. Their 48-to-64 change is at most
4.89e-6. Farther from grazing both legs are stable to about 2.4e-13.
Thus the upper opposite-leg near-singular integration still needs a
solved-state uncertainty check; the lower-source result cannot certify
it. No source or observation has been displaced to obtain these checks.

Targeted remedy for the 4.31% cap error, 2026-10-26
--------------------------------------------------

The 4.31% is an endpoint-mapping discrepancy on one cap-connected
field line, NOT a permitted jump between neighbouring tubes. It is
measured at longitude 0.7, leg 0, angle 0.00375: about 75 metres from
the lower footprint. Steady ideal Faraday requires the two endpoint
electric covectors to agree. This point and normalization are kept
fixed in every comparison below.

``cap_refinement.py`` adds only missing bounded, net-current-balanced
cap FAC directions. It preserves the existing potentials, currents,
singular residues, separating sheets and both load laws. Source
integrals are prepared once and reused. Block elimination re-solves
ALL coefficients, including both Hall cross directions; it does not
retain the old solution or fit an electric residual.

The original p<=3, m<=12 currents remain in every case. The table's
p/m describe the additional p>=4 bounded-cap family, not a global
spherical-harmonic cutoff. Each solution uses the same lower source
grid, upper work nodes and independent boundary probes.

.. list-table:: Actual re-solves, not finer evaluations of one state
   :header-rows: 1

   * - Bounded-cap p / m
     - Additional currents
     - Mapping error at angle 0.03
     - Mapping error at angle 0.00375
   * - 5 / 3, retained control
     - 0
     - 1.721%
     - 4.30946%
   * - 6 / 3
     - 14
     - 0.82263%
     - 2.03105%
   * - 9 / 3
     - 56
     - 0.55960%
     - 1.71737%
   * - 5 / 8
     - 40
     - 1.13309%
     - 3.22188%
   * - 6 / 8
     - 74
     - 0.33209%
     - 1.66277%
   * - 9 / 8
     - 176
     - 0.023489%
     - 0.795893%

Thus the restricted cap-current space is a substantial cause of the
plateau: the original discrepancy falls by about 81.5%. Longitude and
transverse freedom both matter. The final case has 3845 coordinates,
4.8% more than the retained control; no new singularity scale or boundary
condition is introduced. This is partial convergence, NOT a proof that
the final 0.796% is acceptable or that all fields converge uniformly.

Controls on this case are explicit:

* Work order 16 to 24 changes D by 3.97e-13 relative and the state by
  5.56e-9 relative. The independently evaluated near-footprint mapping
  ratio changes by 4.53e-11. Halving the diagnostic stencil leaves the
  local curl unchanged too.
* Fresh lower Green evaluation at source order 32 gives 0.79589308%,
  versus 0.79589314% with the saved scalar. Order 40 at BOTH endpoints
  gives 0.79602578%. Source/derivative uncertainty is nonzero, but is
  far too small to account for the remaining mapping error.
* On the order-32 probe set, maximum current-continuity defects are
  3.15e-5 lower and 1.53e-4 upper, normalized by local current/radius.
  These are not uniform current bounds. The constitutive ideality
  identity holds to 2.81e-15 on these probes.
* On the order-24 work state, finite-distance interface approaches give
  lower tangential-E jumps decreasing to 2.84e-8 and 9.19e-9 relative;
  the upper jump decreases to 3.81e-5. Lower sheet-current defects also
  decrease. These are approach checks, not exact limiting estimates.

There is an important failure alongside the improvement. At the SAME
near-footprint cap probe, lower ``a|curl E|/|E|`` is 0.53967, and fresh
Green evaluation gives 0.53969. This radius-normalized derivative is
not a percentage E error. It does not converge monotonically in the
table's re-solves. The northern closed-side value at angle 1.54 is
0.32429. Therefore these states do NOT yet pass steady Faraday closure
and must not be promoted to a validated production model.

The ``--paired-potentials`` control also reuses every new CF scalar as
an independent lower DF potential, retaining all original functions.
For p9/m8 this adds another 176 coefficients. It leaves the mapping
error at 0.80403%, while lowering the selected cap curl to 0.14407;
other probes do not improve uniformly. The new potentials strongly
overlap the retained space (Hall Schur condition about 1.85e12). This
is not evidence for adopting a larger paired-potential architecture.
The checker keeps their coefficients separate from FACs, and its curl
component labels explicitly include this extra diagnostic family.

The subsequent ``cap-p9-m8-closed-log-m24-w16`` control combines the
cap refinement with the independently prepared 49 closed logarithmic
currents. It retains 3894 coefficients and gives 0.79675% at the cap
mapping probe. At the northern closed footprint, longitude 0.7 and
chart distance 0.00375 (about 24 m), the saved-source curl drops from
0.82396 to 0.08434 in the same ``a|curl E|/|E|`` normalization.
However, the corresponding two longitude-2.7 closed probes rise to
0.33910 and 0.34651, and the cap curl remains 0.47241. The recorded
Faraday-scale checks halve the diagnostic step and isolate current,
tied-lifting and logarithmic-potential contributions. This confirms
that the coupled asymptotic balance matters, but does NOT establish
uniform improvement or a completed remedy. The combined state's hash is
``47786d8b36c0eb034e440981fcd4556c5e5f754bc485268c88a19935d8094bae``.
Fresh order-32 Green evaluation gives 0.08541 at the northern closed
24-m probe and 0.47242 at the cap probe. The source interpolant is not
the main cause of either remaining derivative defect.

The order-24 candidate is ``cap-p9-m8-w24.npz``, SHA-256
``042a491949e3df227aa9dbb2c7a56dfd25841a3754ad02a20f383f04829528f6``.
The ``cap-p*-m*-w16-boundaries.json``, ``-direct32.json``,
``-direct40.json``, ``cap-p9-m8-w24-boundaries.json`` and
``cap-p9-m8-w24-interfaces.json`` reports identify their own exact states.
The paired candidate is a separate rejected-as-complete control, not
an inherited improvement to this hash. No H or dynamic trajectory has
been assembled for these new current spaces. The remaining gate is
coupled local Faraday/current convergence, not more work quadrature,
energy-only reruns, removing FACs, or imposing sheet-normal E continuity.
The present improvement does not prove that all remaining errors are
purely numerical; unresolved interface/closure consistency still needs
to be tested, rather than assumed.

``cap-refinement-final-tests.xml`` records 156 passing focused NumPy/fallback
tests. New tests verify preservation of every old alpha/sheet field
under both radial and Fourier embeddings, zero net current and zero
added sheet flux, and independent CF/DF amplitudes in stored/direct
boundary evaluation. These tests are not physical acceptance evidence.
Ruff formatting/lint and the strict Sphinx build pass. Unsupported
extra-state layouts are rejected before the logarithmic-current solve,
rather than misinterpreting a paired potential as FAC.

From the repository root, prefix each driver below with this audit
directory, and use full audit paths for BASE, UPPER, SOURCES and OUT::

   python cap_refinement.py --steady BASE --upper UPPER --degree 9 \
       --longitude-degree 8 --source-order 24 --prepare-only --output SOURCES
   python cap_refinement.py --steady BASE --upper UPPER --degree 9 \
       --longitude-degree 8 --sources SOURCES --work-order 24 --output OUT
   python steady_check.py --steady OUT --steps 0.0001 \
       --closed-angles 0.8 1.54 --cap-angles 0.03 0.00375 \
       --source-order 32 --output CHECK

BASE is ``work-angle-q24-n128.npz`` and UPPER is
``upper-q48-n128-s24.npz``. SOURCES is ``cap-p9-m8-s24.sources.npz``.
Choose fresh output paths; recorded evidence is never overwritten.

One active model and validation sequence
----------------------------------------

Keep one magnetic coefficient state a(t). FAC transport, magnetic
reconstruction, boundary currents and ribbon flux are linear maps of
that state on the fixed background geometry. In particular, ribbon
flux F a is a derived field, not an extra evolving state. With this
audit's forcing sign, the intended evolution and mapping are

.. math::

   H\dot a + D(t)a = -f(t),\qquad
   e_{\rm end}-e_{\rm start}=-F\dot a.

The second relation reconstructs/checks Faraday mapping; it is not an
additional least-squares evolution law. Closed lines and cap segments
use the same oriented endpoint relation, with lower/lower and
lower/upper endpoint laws respectively. This organization retains the
FACs, separating sheets, potential part of ribbon flux, and all
magnetic-energy cross terms. It does not introduce exterior dynamics.

Use one ordered validation path on a frozen representation:

1. Check geometry, current balance, scalar derivatives and interface
   traces independently of a solve.
2. Solve steady boundary work; reintegrate retained and additional
   potential/current test directions. Keep controls that are already
   in the trial space so diagnostic truncation cannot masquerade as
   a missing physical equation.
3. Check local boundary equations, endpoint mapping and interface
   approach. Refine the identified representation, not every degree.
4. Assemble complete magnetic energy, re-solve dynamics, and evaluate
   boundaries, currents, ribbons and energy on that SAME trajectory.

The present gate is steps 2--3. Analytic energy tests can proceed
independently, but expensive checks of an older trajectory do not
advance this gate. Historical experiments below are reproducibility
records, not competing active model options.

Current representation and evidence
-----------------------------------

``work-angle-q24-n128.npz`` is the current steady control (3669
coordinates, including all 523 FAC/sheet coordinates), SHA-256
``bc2df18db3e67380f41c95e0bb542f941b3d11c699da98d268a52bc528f5f5cd``.
It uses the shared-derivative geometry, differentiated lower scalar
sources and direct upper Green fields. Its relative algebraic residual
is 1.79e-15. That is NOT an independent physical validation.

The old lower cap interpolant assumed that even Fourier modes were
smooth in mu=sin(angle), while only odd modes needed a cos(angle)
factor. Apex longitude is not a physical polar azimuth. A smooth
physical scalar can have first-angle terms in even Fourier modes too.
The new scalar interpolant uses the traced chart angle for EVERY mode,
with the correct chain rule for the saved mu slopes. It keeps the same
24 source nodes, local degree-at-most-eleven Hermite pieces, all modes,
common scalar endpoints and physical footprint-flux traces. No smoothing,
fitted correction, source displacement or extra state is introduced.

A simple counterexample makes the distinction explicit. On a polar
chart reparameterized by azimuth ``v + epsilon*sin(v)``, the smooth
Cartesian scalar has

.. math::

   \psi=\cos a\cos(v+\epsilon\sin v)
       =\cos a\left(\cos v-\frac\epsilon2
                  +\frac\epsilon2\cos2v+O(\epsilon^2)\right).

Near the pole, cos(a) is first order in distance, whereas 1-sin(a)
is second order. Both m=0 and m=2 therefore need the very first-order
term that the old even-mode mu polynomial could not represent exactly.
The regression test uses this reparameterized chart, not just an
axisymmetric dipole case where the old assumption happens to work.

Evidence on this steady solution is in ``steady-equations-angle.json``
and ``steady-direct-angle-q32.json``. The latter contracts the SAME
amplitudes into fresh Green integrals at independent probes:

* The largest sampled polar-cap lower-current continuity defect falls
  from 9.98e-3 to 4.20e-6, normalized by local ``|K|/a``. Fresh Green
  integration confirms the smaller defect is a source-representation
  improvement, not a changed FAC law.
* The largest sampled closed-side ``|curl E|/(|E|/a)`` falls from 0.759 to
  0.146. Fresh direct sources retain that larger remaining defect:
  their maximum change in this normalized diagnostic is 1.33e-5.
  Halving the differentiation step also leaves the defect. It is not
  a percentage error in E, nor explained by diagnostic differencing.
* The maximum sampled endpoint-mapping defect is still 1.72%; changing
  to direct sources changes the reported ratios by at most 4.97e-8.
  This refers to the original probe set, NOT an interface bound. The
  closer approach below finds a larger defect. The polar repair does
  NOT complete steady closure.
* Lower tangential-E jumps decrease to about 1e-8 relative at the
  closest approach. Sheet endpoint-current defects also decrease with
  approach distance. The upper finite-distance E jump is 3.35e-5;
  these are approach checks, not exact limiting or uniform bounds.

``steady-loops-angle.json`` independently integrates E.dx rather than
differentiating it. At the selected near-footprint rectangles, the
largest ``|circulation|/(max|E|*perimeter)`` is 1.57e-5. Changing contour
order 8 to 12 changes the circulation by at most 6.1e-15 in the SAME
normalization. The small loop residual and larger radius-normalized
curl are different observables at different length scales; neither
should be relabelled as the other or used to hide a failed equation.

The earlier mu-based work control at orders 16 and 24 changes the
steady coefficients by only 6.80e-9 relative. Increasing work quadrature
was not the cure. Local trial-space consistency/refinement is the next
remaining question; changing the boundary law is not justified by
these interpolation findings alone.

The current source metadata is ``lower_source_cap_coordinate``. Its
placement matters: lightweight diagnostic and energy readers keep the
``lower_source_*`` fields without loading dense H/D matrices. The first
angle-based steady artifact above used ``lower_cap_coordinate``; the
stored-source reader accepts that spelling only at this file boundary.
Older, unmarked artifacts retain their original mu representation.
Do not silently reinterpret a saved source when testing its solution.

Audit cleanup and scope
-----------------------

* Work, local derivatives, interface checks, contour integrals and
  scalar energy quadrature use the same stored scalar and derivatives.
  ``--direct-lower`` now reaches ALL requested boundary diagnostics;
  previously it did not reach the contour/interface branches.
* The active geometry preparation, source preparation, work assembly,
  volume preparation and checks share ``load_tube_geometry``. It loads
  the volume coefficients AND endpoint/flux maps together. Six copied
  loaders are removed; no new geometry class or alternate fit is added.
* Local Hermite evaluation no longer builds unused global nodal
  polynomials. The local numerical representation is unchanged.
* ``interpolate_upper_sources`` is an explicitly historical
  polar-Fourier trial, not a general IGRF regularity identity. It is
  absent from the rebuilt upper work. Existing FAC/potential trial
  envelopes are distinguished from interpolation of arbitrary fields;
  no physical current direction is removed on this evidence.
* The older ``green_probe_check.py`` now rejects saved Hermite-source
  histories instead of silently reconstructing their earlier lifting.
  Its historical quadrature comparisons remain reproducible. Use the
  scalar-aware energy drivers for scalar-source trajectories.

The 420 focused NumPy/fallback tests pass (``representation-audit-tests.xml``;
321 seconds). Ruff formatting/lint and the strict Sphinx build pass.
Four pytest warnings concern JUnit record-property formatting, not
calculations. The source/geometry tests include nonuniform polar azimuth, saved-source
metadata, scientific axes, scalar gauges, exact Stokes circulation and
the direct-source switches. Successful tests do not establish full-model
acceptance. The older experiments below explain the diagnosis; they
are not substitute trajectories or current acceptance evidence.

``steady-equations-audited.json`` repeats every local, mapping and
interface check after cleanup. All numerical results are exactly equal
to ``steady-equations-angle.json`` on the same steady-state hash. The
cleanup therefore changes neither the solution nor its residuals.

Reuse without another representation
-------------------------------------

The follow-up simplification leaves the source grids, quadrature rules,
state and physical laws unchanged:

* Lower current and lifting sources share one geometry-Jacobian
  evaluation per region. Saved-source control columns reproduce every
  scalar value, slope and interface trace exactly.
* Steady weak checks contract the saved scalar sources once per fixed
  state, then reuse them across probe batches. Selecting cap test
  columns uses array slices instead of a dense padded identity map.
* Upper evaluation can apply a small batch of current amplitudes
  without constructing the full output map and its closed-current
  zero block. Empty cap enrichment skips its Green quadrature.
* The saved work diagonal is read once for all weak quadrature orders.

Adaptive Green integration still evaluates raw unit-source columns.
Contracting small physical amplitudes before an unchanged absolute
quadrature tolerance would silently weaken accuracy; this optimization
does not do that. Fixed quadrature and subsequent coordinate products
can safely share and contract their arrays.

``steady-weak-space-simplified.json`` reproduces all numerical outputs
of ``steady-weak-space.json`` exactly. Its elapsed time is 69.7 seconds,
versus 69.4 seconds previously: no end-to-end speedup is claimed.
``steady-equations-simplified.json`` repeats all 123 boundary, mapping
and interface records of ``steady-equations-audited.json``. The largest
change in dimensionless mapping defect is 2.58e-14; differentiated curl
and current-defect changes are below 7.92e-11 and 1.26e-11 respectively.
Both use the current steady-state hash above. These are preservation
checks, not improvement of the unresolved physical residual.

The follow-up regression run passes 447 NumPy/fallback tests in 326
seconds, including source/interface, scalar representation, tube-field,
spectral/toroidal energy, boundary-work and field-line induction tests.
The selected files are ``test_igrf_validation_workflow``,
``test_igrf_interface_transmission``, ``test_igrf_spectral_energy``,
``test_igrf_steady_electric``, ``test_igrf_interface_potential``,
``test_igrf_tube_field``, ``test_igrf_toroidal_energy``,
``test_igrf_boundary_work``, ``test_igrf_currents`` and
``test_field_line_induction`` under ``tests/``. These checks exercise
the reusable mathematics; they do not certify full IGRF closure.

Residual localization and independent weak tests
------------------------------------------------

``steady-mapping-approach.json`` evaluates the SAME steady solution
closer to the footprint. It contains the reproduction source, source
orders, hashes, raw endpoint fields and Jacobians. At longitude 0.7,
cap leg 0, the mapping defect rises from 1.72% at angle 0.03 to about
4.31% at angle 0.00375. With direct Green sources at BOTH ends, orders
32/40 give 4.309464%/4.309445%. The corresponding leg-1 values are
1.665790%/1.665260%. At these probes direct lower Green integration
changes the saved-scalar result by at most 1.75e-11 in the dimensionless
ratio. These are finite approaches, not an asserted limiting value.

The original worst cap probe is only about 4.7 km from the lower
footprint; the closed-side curl probe at angle 1.54 is about 1.3 km
away. The dominant mapping discrepancy is transverse to the footprint,
not along it. Consequently the small tangential-E interface jump does
not bound this endpoint-mapping error. The chart amplifies transverse
covectors, but the covector itself differs by about 1.8% at the cap
0.03 probe: this is not floating-point loss in an ill-conditioned
coordinate solve. Nor should a new continuity condition be imposed on
the electric component normal to the sheet; that jump is allowed.

The contour-area-normalized curl agrees with the local differentiated
curl to a few percent on the selected lower loops. The much smaller
perimeter-normalized circulation reflects the short physical loop
width. It is not evidence that the local Faraday defect is spurious.

``steady-weak-space.json`` independently reintegrates every retained
lower potential test and additional directions on this unchanged
solution. The mathematical check is

.. math::

   K_\chi=\widehat r\times\nabla_S\chi,\qquad
   \int_S K_\chi\cdot E\,dS=-\int_S\chi\,\operatorname{curl}_S E\,dS.

Continuity of chi and the physical interface traces is needed when
combining regional integrals. The new manufactured SH test verifies
this sign and normalization independently of the assembled D rows.
The reported dimensionless work divides each signed moment by the
test's Pedersen norm times the total lower dissipation norm. It is NOT
a local relative electric-field error or a complete dual-norm bound.

* Retained 2558 lower potential directions: maximum 2.66e-12.
* 392 additional C1 closed-belt knot directions: maximum 4.79e-7.
  Changing work order 16 to 24 changes these normalized moments by at
  most 7.16e-15. Knots are 0.875, 0.9375, 0.96875 and 0.984375 in the
  normalized closed-belt mu coordinate. They add no FAC or sheet flux.
* 28 free-DF tests using the already saved bounded-cap CF scalars:
  maximum 2.53e-10, with order change below 5.91e-16. This particular
  scalar-sharing enrichment is therefore not supported as the main
  cure by these tests.

This separates assembly consistency from trial completeness: the
retained potential equations are genuinely satisfied, but at least
some additional physical test directions are not. It does not prove
that every remaining mapping error is a potential-resolution error.
The current family has only degree-3 transverse cap functions through
longitude degree 12, with degree-4/5 additions through longitude degree
3. Independent cap-current tests are needed to separate the current
test-space limitation from lower curl closure. Counting 3669 total
coordinates alone says little about either local approximation.

The first additional cap-current test is recorded in
``steady-cap-p6-work.json`` and ``steady-cap-p6-work-analysis.json``.
It tests p=6, m=0 on each cap, with retained p=4/5 controls, preserving
zero net current and zero grazing residue. Work and flux quadratures
converge, but a global-SH representation of the TEST currents does not
yet converge. At diagnostic cutoffs 16/32/64, the leg-0 p6 raw work is
1.90e-8/8.41e-9/2.46e-9; its retained p5 control is
-2.32e-8/-7.31e-9/-1.78e-9. The retained controls show that these cannot
yet be interpreted as missing physical equations or missing state
directions. They expose a diagnostic truncation error instead.

The direct conforming-Green follow-up below resolves these six tests
without global refinement of the simulation. Current-test work becomes
purely a test of endpoint voltage matching only after surface curl closure:
while curl remains nonzero it mixes both defects. Separate potential and
current controls remain necessary.

The energy matrix cannot explain these steady defects: the solve is
D x = -f and uses no H. Increasing energy quadrature or evolving this
state cannot repair its steady boundary equations. The next controlled
re-solve must refine the identified potential/current directions while
retaining the old space, source singularities and interface laws, then
repeat the same probes and test moments. Only after steady closure
converges should complete magnetic energy and dynamic ribbon/volume
checks be assembled on that SAME representation and trajectory.

``steady-linear-solve-check.json`` also repeats the identical finite
system with diagonal equilibration and one residual-correction step.
The coefficients change by 1.04e-11 relative and E at the offending
closed/cap probes changes by at most 1.19e-11 relative. This supports
excluding ordinary linear-solve roundoff as the percent-level cause.
It is NOT an extended-precision proof: on this host, np.longdouble has
the same machine epsilon as float64. The physical solver is unchanged.

The persistence audit found another concrete, separate defect: four
lightweight readers dropped the initial ``lower_cap_coordinate`` key
and could reinterpret an angle artifact as mu. They now share
``read_lower_scalar_sources``, which canonicalizes that file metadata
without loading H/D. Energy-band compatibility checks compare the
coordinate too. The current steady checker already loaded it correctly;
this bug does NOT explain its physical residuals. The old component
source interpolation driver now rejects scalar-source artifacts rather
than silently evaluating a different source.

A second file-contract risk is fixed in new source/work preparations:
cap radial and Fourier degrees now accompany their coordinate array.
Its 42 rows could otherwise mean p5/m3 OR p13/m1. New metadata rejects
that silent reinterpretation; older sources use the explicit degrees
in their matching reports. Existing sources and amplitudes are not
rewritten. The base p3/m12 lifting constants and upper SH16/m12 family
remain selected benchmark choices, not a general configurable model.
The latter's family identifier should become explicit before admitting
other upper potential families; a matching matrix size is insufficient.

The active experiments still import reusable calculations from dated
audit directories. That is a remaining structural limitation, not a
physics fix. Consolidate the validated scalar/current/trace contracts
into cohesive modules once the selected trial passes the independent
checks; do not promote historical alternatives or declare them correct
simply because they remain reproducible.

Verification after this audit: the 454-test focused CPU suite passes
(``weak-space-audit-tests.xml``, 322 seconds). The final reader/cap-contract
and interface selection passes 44 tests (``source-contract-tests.xml``).
These selections overlap; their counts must not be added. Ruff lint and
format checks, whitespace checks and the strict Sphinx build also pass.
Four full-suite warnings concern JUnit record-property formatting.
None of these results changes the full-model acceptance status.

No new boundary law, scalar-field smoothing, fitted residual subtraction,
FAC deletion or additional exterior state is justified by these checks.
The remaining limitation is not yet proven to be purely numerical;
the necessary test-space and interface checks must precede that claim.

Logarithmic Faraday growth: a localized cause
--------------------------------------------

``steady-faraday-log-confirmation.json`` holds the steady state and trial
fixed and varies distance from the footprint, not model resolution.
``faraday_scale_check.py`` separates CF current, tied lifting, free
potential and drive. It also isolates the free logarithmic basis shapes
from their stored coefficients, using the canonical trace evaluator and
the unchanged physical resistance law.

On the northern closed side at longitude 0.7:

.. list-table:: Fixed-state approach to the footprint
   :header-rows: 1

   * - Chart distance
     - Surface distance (m)
     - ``a |curl E| / |E|``
   * - 0.03000
     - 1531.7
     - 0.14869
   * - 0.01500
     - 382.93
     - 0.22625
   * - 0.00750
     - 95.731
     - 0.30469
   * - 0.00375
     - 23.933
     - 0.38337

The electric magnitude stays bounded, about 1.03e-7 in the audit units.
The CF and tied-lifting curls approach finite values on these probes;
the growing part is in the free potential. Physical distance is quadratic
in the chart distance here, so halving the angle moves about four times
closer. The radius-normalized curl is NOT a relative E error.

For the stored closed logarithmic shape

.. math::

   \chi=A(v)\mu^2(1-\mu)^2\log(1-\mu),\qquad
   K_\mu=n\times\nabla_S\mu,

the leading coefficient of ``curl E`` versus log physical distance is

.. math::

   C_{\log}=2A(v)K_\mu\cdot R K_\mu.

Here chi is the scalar producing the divergence-free sheet current;
the audit's magnetic normalization is already included in its load map.
The predicted coefficient uses geometry and the constitutive tensor,
not numerical differentiation of E. Between chart distances 0.0075
and 0.00375, agreement with measured logarithmic slopes is 0.030% and
0.061% on the two legs at longitude 0.7, and 0.020% and 0.074% at 2.7.
Halving the independent fourth-order stencil changes curl by at most
3.7e-5 relative in that comparison window. The closest additional probes
in the report lose derivative accuracy; they are not stronger evidence.

Fresh source checks ``steady-closed-log-direct32.json`` and
``steady-closed-log-direct40.json`` bypass the saved lower scalar.
At distance 0.00375 and longitude 0.7, source orders 32/40 give
``a|curl E|/|E| = 0.383291852 / 0.383291835`` on leg 0 and
``0.313927156 / 0.313927085`` on leg 1. Increasing source integration
accuracy does not remove the logarithmic defect.

This is an unmatched logarithmic Faraday balance, NOT a reason to
forbid every logarithmic potential. In local orthonormal surface
coordinates x (across the footprint) and y (along it), write

.. math::

   K=\nabla_S\psi+n\times\nabla_S\chi,\qquad
   \chi=\chi_{\log}x^2\log|x|+\cdots,\qquad
   \alpha=\alpha_{\log}\log|x|+\cdots.

The unit directions obey ``e_y = n cross e_x``, with n outward from
the ionosphere. The stored shape has
``chi_log = A |grad_S mu|^2`` separately at each conjugate footprint;
raw coefficients A alone cannot be compared between the two ends.
Current continuity gives ``Delta psi = -B_r alpha``. With ``E=R K``
and a smooth drive, the leading normal Faraday equation is

.. math::

   \dot\beta_{\log}+2R_{yy}\chi_{\log}
       -R_{yx}B_r\alpha_{\log}=0,

where beta_log is the coefficient of a possible logarithm in the TOTAL
normal magnetic perturbation, including current and potential fields.
Conjugate endpoints share alpha along the same background line; arbitrary
independent corrections at the two ends would violate current transport.
Changing a nonzero smooth scale inside the logarithm changes only its
bounded part, not alpha_log.

The represented steady state has zero rate and a bounded polynomial
closed-FAC family, but nonzero free logarithmic curvature. The continuous
force-free condition does not itself exclude an integrable logarithmic
FAC profile, which could supply a balancing term. A clean next trial
must therefore coordinate current, potential and rate asymptotics and
re-solve. Deleting the free logarithm, imposing a post-hoc cancellation,
or adding unrelated boundary equations would not establish that balance.
In particular, dynamic normal-field logarithms may require nonzero free
curvature. No such model modification is made in this diagnostic.

The exact local calculation is tested in
``test_logarithmic_potential_curvature_requires_matching_faraday_balance``.
It checks the curl, a nonzero CF/DF cancellation, continuous potential
and first derivative, and finite integral of the squared gradient.
Consequently a small energy/work norm can coexist with a logarithmically
growing derivative. If the nearest physical probe scales as N**(-p), an
unmatched log term gives a sampled maximum proportional to log N.
This explains growth under closer sampling; it does NOT demonstrate
divergence of a sequence of re-solved solutions as basis degree increases.

Coupled logarithmic currents: controlled preparation
----------------------------------------------------

``closed_log_sources.py`` adds the admissible source
``alpha = log((R-u)/(R-a)) F_m(v)`` on both conjugate legs. The same
coefficient follows the entire closed field line; paired fluxes conserve
net current and add no separating sheet. Its lower CF scalar is a Green
integral, not a fit to the measured Faraday residual. The known leading
``x^2 log(x)`` term is evaluated analytically in both scalar and gradient.

``log_current_solve.py`` keeps the original potentials, FACs, sheets and
boundary laws, and includes both directions of every old/new Hall work
term. Twenty-five additional currents give 3694 coordinates. The old
matrix block is unchanged, but the complete state is re-solved. These
files contain steady solutions only, not new dynamical histories.

The first ungraded ``coupled-log-g12`` and ``coupled-log-g24`` solves are
rejected numerical controls. The source quadrature resolved the Green
singularity but not the new endpoint source logarithm. An exact quadratic
change of integration variable, including both Duffy Jacobians and the
Green-log product weights, reduces four IGRF probe differences between
orders 24/32 from roughly 1e-7 to 1e-11 without adding nodes. Independent
analytic moments and dipole surface/volume fields test this change.

The graded g24 re-solve still fails steady closure: at the original
near-footprint cap probe its mapping error is 4.309%, and at 24 metres
on the northern closed side ``a|curl E|/|E|`` is 0.367. Its small matrix
residual is not an equation-validation result. The diagnostic
``coupled_current_condition_check.py`` shows why coefficient changes
alone are misleading: the independent new-current squared norm is only
about 1e-6 to 1e-5 of its raw norm after projection off the complete old
space. This projection is diagnostic only; it removes no trial modes.

A second, distinct error is now isolated in endpoint preparation.
After subtracting the leading singularity, the closed scalar generally
still contains ``C(v) x^3 log(x)``: it is C2, not analytic. The no-source
cap side is smooth. Averaging their extrapolated traces imports the
closed-side error into the much narrower first cap cell. With N Gauss
samples, the closed endpoint error can scale as N**(-6), while the cap
cell's physical width scales as N**(-4). Its second derivative error
can therefore GROW as N**2. This is an interpolation failure, not evidence
that Faraday induction itself diverges with resolution.

``test_igrf_log_source_traces.py`` reproduces this with exact manufactured
values and gradients. The old trace correction is
``delta*(1-4*t^3+3*t^4)`` in normalized cap angle t; its second derivative
in physical distance also contains a spurious inverse-angle term.
The new logarithmic preparation takes the common value and gradient
from the regular cap limit, using the same no-sheet continuity law and
the actual chart metric. This choice is explicit in the saved sources.
Default preparation of the older polynomial currents is unchanged.
No evolution residual, constitutive-law fit or smoothing scale enters
this source calculation. Direct source and coupled-solve checks must
still establish its accuracy before energy and dynamics are assembled.

Completed re-solves and controls, 2026-10-26
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The regular-side trace is now implemented and tested. Cap-gradient
extrapolation uses the traced angle, as does the cap scalar, rather than
assuming smoothness in sin(angle) at the distant pole. This is an
explicit preparation option; the stored arrays define evaluation, so
older steady matrices still use their original fields.

``closed-log-captrace-g24-n64-s24-m12`` lowers the maximum sampled cap
gradient discrepancy from 4.288e-3 to 1.490e-6. The matching-m24/n128
preparation lowers it further to 2.993e-8; its maximum cap scalar
discrepancy is 2.659e-11. Closed-side source interpolation remains less
accurate (maximum sampled relative gradient difference 4.124e-5 in the
m24 preparation), and must not be described as uniformly exact.

The m12 and m24 coupled re-solves do NOT pass steady closure:

.. list-table:: Same-state physical boundary checks
   :header-rows: 1

   * - Added current m / work order
     - Cap mapping defect at the near-footprint probe
     - Northern closed ``a|curl E|/|E|`` at 24 m, longitude 0.7
   * - 12 / 16
     - 4.30946%
     - 0.39051
   * - 24 / 16
     - 4.31030%
     - 0.37000
   * - 24 / 24
     - 4.31030%
     - 0.37000

The last two systems have 3718 coordinates. Their hashes are
``75e29cb4690ba6840861fb2c43b6b4118ff0544c9aaf2eed3b2827cdb4ffd810``
and ``e3df63f72c5a31c7c7036280a838f7342b1c5e84a0ec0d3d79fce1d3d97d9a3c``.
Both are independently re-solved, not re-evaluations of a reused state.
Their relative algebraic residuals are about 2e-15. Increasing work order
16 to 24 changes the new-current block by 1.53e-10 relative and the cross
blocks by less than 8.4e-12. It does not change the physical conclusion.

``coupled-log-captrace-g24-m24-direct32.json`` bypasses the lower scalar
interpolant on that same order-16 state. Its northern closed curl at
24 m is 0.36891, versus 0.37000 from the saved scalar. At longitude 2.7
the direct curls are 0.36851 and 0.38770 on the two legs. Thus the source
interpolation contributes a small error, but does not explain away the
remaining Faraday defect. Ideality in the boundary laws holds to roughly
5e-15 on the sampled probes; that algebraic identity does not imply
field-line mapping or Faraday consistency.

The new sources and all old/new Hall terms are now available, but merely
adjoining independent logarithmic currents is not a demonstrated fix for
the coupled asymptotics. Small weak work and a positive dissipation form
do not control the unresolved strong derivatives. The next required
check is coordinated potential/current approximation, including the
known omitted cap-current directions, not more work quadrature or an
energy-only rerun. Replacing weak rows with fitted trace equations would
change the evolution and would require a fresh physical-energy proof.

There is still no dynamical trajectory or complete H for this trial.
Energy, ribbon-rate and dynamic Faraday acceptance have therefore NOT
been completed or borrowed from older histories. The focused numerical
and workflow selection passes 200 tests (``coupled-source-tests.xml``);
Ruff and strict Sphinx checks pass. No physical acceptance follows from
those software checks.

Reproduce from the repository root, using paths in this audit directory
for GEOMETRY, BASE, SOURCES, STEADY and each fresh OUT::

   python closed_log_sources.py --geometry GEOMETRY --grid-order 24 \
       --longitudes 128 --source-order 24 --longitude-degree 24 \
       --probe-order 32 --output SOURCES
   python log_current_solve.py --steady BASE --sources SOURCES \
       --order 24 --longitudes 128 --output STEADY
   python steady_check.py --steady STEADY --steps 0.0001 \
       --closed-angles 0.8 1.54 --cap-angles 0.03 0.00375 \
       --source-order 32 --output OUT
   python faraday_scale_check.py --steady STEADY \
       --distances 0.03 0.015 0.0075 0.00375 --output OUT

Prefix each driver by this audit directory. BASE is
``work-angle-q24-n128.npz`` and GEOMETRY is ``shared-geometry-control.npz``.
Each report records its exact source and state hashes. Use distinct OUT
paths for each check; the drivers refuse to overwrite evidence.

Two independent weak-space controls
-----------------------------------

``potential_complement_check.py`` removes retained-space overlap from
12 selected additional potential tests in the physical Pedersen norm.
It uses the Schur complement of their Gram matrix, not a change to the
solution. ``potential-complement-check.json`` gives a dimensionless
selected-complement dual residual of 1.4376567e-6 / 1.4376572e-6 at
orders 16/24. The complement is positive without eigenvalue clipping,
shifts or discarded directions. This selected norm is not a complete
coupled-space error bound; overlap does not explain away the local curl.

``cap_current_check.py`` integrates the six cap test currents directly
with the conforming Green inverse, removing the earlier diagnostic SH
cutoff. ``steady-cap-direct-g24-v64-s24-w16-v64.json`` gives signed p6/m0
moments -6.72235e-11 and +4.34595e-11. Dividing by
``|lower test work| + |upper test work|`` gives -2.54217e-5 and +2.20462e-5.
Retained p4/p5 controls close within 8.25e-18 in raw work; their
identical-node reference contractions close within 2.72e-18.

Doubling source/work longitudes 32 to 64 changes the p6 moments by
0.0398% and 0.00535%. Off-grid scalar-gradient differences from fresh
Green integration are below 1.88e-7 relative. Source probe orders 24/32
change those direct gradients by less than 1e-11 relative. These controls
resolve omitted bounded-cap current directions, but do not show that
they account for the full 4.31% cap mapping discrepancy. They are
separate evidence from the closed-side logarithmic diagnosis.

All three drivers use the same steady-state hash printed above. The
diagnostics add no physical state or smoothing and perform no re-solve.
With STEADY naming that artifact, UPPER its matching upper preparation,
and OUT a fresh report path, run the drivers from the repository root
with the environment below (prefix each driver by this audit directory)::

   python faraday_scale_check.py --steady STEADY --output OUT
   python potential_complement_check.py --steady STEADY \
       --weak-report steady-weak-space.json --output OUT
   python cap_current_check.py --steady STEADY --upper UPPER \
       --grid-order 24 --source-longitudes 64 --source-order 24 \
       --work-order 16 --work-longitudes 64 --probe-order 32 --output OUT

The weak-report path must also be prefixed by this audit directory.
Exact command options and executed-source hashes are in the reports;
the Faraday and cap reports also embed their executed diagnostic source.
The focused interface-transmission/workflow/steady-electric run passes
77 NumPy/fallback tests. This is not a new physical acceptance claim.

What Faraday permits
--------------------

Let the fixed separating surface have normal n, pointing from minus to
plus, and let brackets denote plus-minus traces. The represented magnetic
field may jump, but contains no delta magnetic-flux layer. Distributional
Ampere, magnetic divergence and Faraday then require

.. math::

   n\cdot[b]=0,\qquad n\times[b]=\mu_0K_\Sigma,
   \qquad n\times[E]=0.

The last condition is not removed by a nonzero or evolving current sheet.
A jump in *normal* E is allowed in this magnetoquasistatic model; charge
and displacement-current dynamics are not resolved. With K_Sigma parallel
to the fixed B0 and E.B0=0, the internal sheet does no electrical work.
Its two internal Poynting-flux terms cancel, rather than becoming an
unmodelled energy sink. These statements do not establish all exterior
boundary or volume equations.

The same conclusion follows from the ribbon equation. On the sheet,
X_s and X_v span its tangent plane. Thus

.. math::

   \partial_s[E\cdot X_v]
       =-[\dot b]\cdot(X_s\times X_v)=0.

A zero electric jump at an endpoint is transported as zero, provided
the reconstructed magnetic rate has continuous sheet-normal trace.
A nonzero seed jump is transported too; ribbon integration cannot fix it.
Endpoint transmission is therefore necessary, not a substitute for
independent normal-Faraday and volume checks.

At a lower footprint, with conormal nu from closed to cap, current
continuity additionally requires ``[K].nu + sheet_endpoint_flux = 0``.
The boundary resistance law must give ``[E].t = 0`` along that curve.
The existing singular potential shapes are compatible with this:
``chi ~ x^2 log|x|`` has continuous first derivative even though its
second derivative contains a logarithm. An integrable logarithm is
different from a delta curl caused by a finite tangential-E jump.

The exact manufactured sheet in ``test_igrf_interface_transmission.py``
checks Ampere, distributional Faraday, ideality and magnetic energy for
``B0=e_z``, ``b=f(t)*sign(x)*e_y``, ``E=-z*f'(t)*sign(x)*e_x``.
Its negative control adds ideal ``E_y=Heaviside(x)`` and exposes the
otherwise hidden delta in Faraday. The existing symbolic ribbon test
independently shows how that seed defect propagates.

Findings on the preceding trajectory
------------------------------------

This section concerns ``joint-complete-energy-fine-2026-10-24`` with
SHA-256 ``e214502431e3077972d1863dbc26a789c715dbbabff2aa9614f08598093e3a9f``.

``check.py`` evaluates the actual saved conforming lower scalar and
upper source interpolants. It does not reuse the older direct-Green
trial in ``trace_interfaces.py``. Total fields include the drive. The
second group of columns applies homogeneous boundary laws to the saved
magnetic ODE rates; these columns are explicitly *not* labelled dE/dt.

The 128-longitude approach checks identify a lower free-potential error
floor. The CF current and its tied potential cancel their electric jump
as intended; the remaining floor is in the free potential. The two
geometric charts share positions and first angle derivatives, but their
physical transverse derivatives X_u do not exactly agree. Because the
chart approaches the footprint quadratically, X_u depends on its SECOND
angle derivative. The mismatch is largest at the same longitude as the
electric defect. This is a geometric interpolation error, not an allowed
physical tangential-E jump.

``geometry.py`` supplies the missing shared Hermite datum. X_u is traced
independently at apex radii on both sides of R; halving the fourth-order
difference step changes it by 1.19e-10 relative. One extra angular
coefficient preserves all old traced angular nodes, separator position
and first angle derivative, and the polar point. All positions,
Jacobians and endpoint maps derive from the SAME new polynomial.

On the prepared geometry, inter-chart X_u mismatch falls from 1.82e-5
to below 2.8e-15 on its longitude nodes; an offset longitude grid gives
1.95e-9. No physical source, current width, constitutive law or trajectory
residual enters this construction. In the fixed-amplitude free-potential
control, the largest near-footprint electric jump falls from 3.09e-11
to 1.78e-14 in audit electric units, and decreases roughly fourfold as
the approach angle is halved. The sampled maximum volume field-alignment
error remains comparable: 3.54e-7 before and 3.61e-7 after. This is not
permission to mix the new geometry with the old source and energy arrays.

There is also a separate upper-source interpolation error. On eight
longitudes, the saved source interpolant approaches a nonzero total-E
trace difference around 7.7e-5 relative to the sampled field scale.
Fresh source integration at orders 24 and 32 instead decreases with the
approach angle. At the smallest tested angle, 4.88e-6, the state-field
difference is 2.08e-6 relative and the order change is 2.02e-9. The
homogeneous magnetic-rate direction has difference 7.75e-6 relative.
These are finite-distance checks, not asserted exact limiting values.

The direct-source control preserves the same physical current, sheet,
impedance and free-potential amplitudes. It therefore localizes this
upper error to source representation, rather than justifying a new
boundary condition. Do not repair it by subtracting a measured electric
jump: source preparation must retain the physical transmission relation,
or work must use directly integrated source fields. A vector-component
patch could silently alter the FAC divergence.

What remains
-------------

The 210 focused equation/interface/rebuild tests pass. The two independent
complete-energy integrations on the original corrected history were
stopped to prioritize the consistent rebuild. Both stopped cleanly;
13 total-energy and 12 selected-equation longitude checkpoints remain
readable, covering 4160 and 3840 observations respectively. No final
energy result was produced. These checkpoints belong to the old geometry
and amplitudes and must not be reused as new-trajectory validation.
The preceding trajectory's local normal-Faraday defects reached 5.85%.
It has not been replaced by a validated dynamic solution. The new steady
checks above isolate representation errors without testing dynamics.

Before another dynamical acceptance claim, rebuild mutually consistent
geometry, source traces, boundary work and magnetic energy, re-solve,
then repeat boundary, current, ribbon and energy checks on that SAME
history. No mode deletion, sheet softening, fitted jump subtraction or
global high-degree increase is supported by these experiments.

The next gate is independent steady boundary closure, which does not
require magnetic energy. Shared energy algorithms can meanwhile be
checked with analytic and manufactured tests. The expensive physical
energy integrations should next target the rebuilt trajectory, rather
than delaying that rebuild to finish superseded trajectory diagnostics.

The replacement focused run passes 170 CPU tests in 176 seconds
(``focused-energy-tests.xml``). These cover analytic single-layer and
toroidal energies, mixed-field cross terms, near-footprint quadrature,
same-trajectory bookkeeping and the shared interface geometry. They
test numerical machinery, not acceptance of the new physical trajectory.
One pytest warning concerns the JUnit report format, not a calculation.

Consistent rebuild
-------------------

Boundary and volume-source preparations are complete. They retain 3669
physical state coordinates, including all 523 FAC/sheet coordinates.
Recomputed balance,
cap coordinates and transmission maps differ from the old maps only at
roundoff (maximum 2.23e-16). The shared geometry still changes their
physical fields and integrals, so none of the old work or energy matrices
is reused. Only the invertible free-potential coordinate maps are kept.

``sources.py`` prepares lower scalar values and independently integrated
gradients on the new geometry. Its upper path evaluates the full current
and sheet field DIRECTLY at the work nodes; there is no upper source
interpolation. ``work.py`` constructs both full boundary forms, retaining
both Hall cross directions, differentiating the same lower scalar in
every occurrence. It saves a fresh steady solution, not a trajectory.
Independent steady closure must be checked before dynamic acceptance.

``volume_sources.py`` separately rebuilds radial current moments on this
same geometry. It checkpoints each sphere and transforms small harmonic
blocks on disk. These moments provide magnetic reconstruction and
potential/current cross terms; they are NOT the complete source-space
toroidal energy or a completed magnetic-energy matrix. The lower
single-layer Gram and complete toroidal source form must also be rebuilt.

The completed upper, lower and volume preparations took approximately
920, 10989 and 4442 seconds. Fresh boundary work and the steady solve
take about four minutes. These are measured stage costs, not an estimate
of time to full validation. Completed physical sources can be reused
when only interpolation changes. Each incomplete checkpoint requires
matching inputs and numerical code to resume; use a fresh path after
code changes. Do not edit a driver during its preparation run.

The new tests independently check the analytic constant-alpha dipole
field, preservation of global current balance, and differentiation of
a manufactured harmonic scalar through the lower source representation.

With REF the unchanged reference history, GEO ``shared-geometry-control.npz``
and NEW a fresh output prefix, the preparation commands are::

   python sources.py --reference REF --geometry GEO --boundary lower \
       --grid-order 24 --longitudes 128 --source-order 40 --output NEW-lower.npz
   python sources.py --reference REF --geometry GEO --boundary upper \
       --grid-order 48 --longitudes 128 --source-order 24 --output NEW-upper.npz
   python volume_sources.py --reference REF --geometry GEO --degree 96 \
       --radial-order 40 --source-order 80 --longitudes 192 --output NEW-volume.npz
   python work.py --lower NEW-lower.npz --upper NEW-upper.npz \
       --lower-order 24 --lower-longitudes 128 --output NEW-work.npz
   python steady_check.py --steady NEW-work.npz --output NEW-check.json \
       --interface-angles .01 .0025 .000625 .00015625

Run the last command only after both boundary preparations complete.
All commands use the repository working directory and environment below;
prefix driver names by this audit directory. Numerical resolutions remain
at the existing trial's levels. No extra physical state, smoothing or
residual subtraction is introduced.

Reproduction
-------------

Use the repository Python environment with ``PYTHONPATH=.:src:../kompe/src``
and ``OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=VECLIB_MAXIMUM_THREADS=1``.
Use fresh output paths; drivers refuse to overwrite evidence.

* ``check.py --history HISTORY.npz --output NEW.json`` checks all three
  interfaces on 128 longitudes, including sheet endpoint current balance.
* Add ``--upper-source-order 24`` or ``32`` to compare direct upper
  sources; ``--longitudes 8 --angles 0.00125 0.0003125 0.000078125
  0.00001953125 0.0000048828125`` reproduces the focused upper limits.
* ``geometry.py --geometry ORIGINAL.npz --degree 24 --history HISTORY.npz
  --output NEW.json`` prepares the shared-derivative geometry and checks
  only the free-potential contribution at fixed amplitudes.

For ordinary nonsingular traces, the jump-condition derivation is also
described in `MIT's Faraday continuity discussion
<https://web.mit.edu/6.013_book/www/chapter1/1.6.html>`_. The distributional
and logarithmic qualifications above are specific to this reduced model.
