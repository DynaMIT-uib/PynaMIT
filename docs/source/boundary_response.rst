Inductive gap and boundary response
===================================

.. note::

   Archived development record, kept unchanged below this note. It contains
   derivations cited by :doc:`upper_boundary`. The adopted model is
   :doc:`inductive_gap_model`.

This chapter develops the inductive-gap extension and records its radial
and dipole experiments. It is not a description of every ordinary
``Simulation`` run. See :doc:`api` for the supported entry points,
:doc:`gap_validation` for the named dipole/MAGE pilot, and
:doc:`igrf_validation` for the active IGRF experiment. Results on one
geometry or saved history do not validate the others.

PynaMIT models the ionospheric response inside a magnetic gap. The excluded
magnetosphere is represented by a linear boundary response, not another
fluid simulation. MAGE may prescribe the reference evolution and the local
plasma properties used to construct that response.

The selected target is **prescribed MAGE plus a nonreturning correction**.
Field lines closing inside the gap retain both ionospheric endpoints and
their inductive coupling. At upper-boundary crossings the correction is
terminated without modeling its remote reflection or return through the
excluded magnetosphere. Crossing this sphere does not imply that the
actual field line is open. This is an explicit exterior approximation,
not a claim to reproduce every globally connected magnetospheric mode.
We choose a **local, memoryless full tangential impedance** for this
termination, with the normal magnetic field evolving by Faraday's law.
This is not an exact reflectionless exterior: modes not matched by the
load can reflect. No remote return is modeled. A frequency-dependent
exterior response is a different, more detailed model, not a requirement
for defining this simpler boundary.

The boundary's physical approximation error is separate from numerical
convergence of that chosen model. The coupled uniform benchmark in
:ref:`loaded-gap-boundary-audit` now measures its effect on ionospheric
electric fields and currents, not only on an isolated boundary response.
It demonstrates potentially substantial oblique-current errors, but is
not a curved-MAGE error estimate or a replacement boundary prescription.

The next controlled step is :ref:`spherical-exterior-storage`: an exact
radial spherical exterior and its storage-retaining slow limit. That limit
recovers the existing unshielded two-state radial model, including exterior
magnetic energy, without an additional dynamical state. This is a radial
result, not a prescription for continuing dipole/IGRF currents outside
the boundary. The curved implementation has not been switched to it.

The subsequent :doc:`exterior_closure` derives the general storage/work
operator and an exact curved dipole continuation. It distinguishes a
connected exterior from independently absorbed crossings and explains
which assumptions remain necessary before choosing a curved replacement.

Physical scope
---------------

The gap retains magnetic energy and induction but not plasma inertia or
finite-speed propagation. No gap density profile is required to solve
these equations. Their physical use nevertheless requires evolution slow
relative to the omitted propagation time, or an interpretation after that
transient. A step is a valid numerical test, not automatically a resolved
physical prediction: even the radial Hall-free relaxation time
:math:`d/(v_{A,M}+\eta_P/\mu_0)` is no longer than the transit time when
the gap speed equals the boundary speed.

The permitted separating sheets can have logarithmically singular
magnetic traces. Finite magnetic energy does not mean bounded fields,
nor uniform validity of :math:`|b|\ll|B_0|` arbitrarily close to an
idealized footprint. Predictions must specify a resolved spatial scale
or a finite-area observable; this model does not predict a physical sheet
width. Singular traces must still satisfy distributional Faraday, not
only its pointwise equations away from the sheet.

Current validation status
--------------------------

The dipole pilot's finite release target, pass/pending gates and stopping
rule are in :doc:`gap_validation`; current IGRF evidence is in
:doc:`igrf_validation`. This chapter retains the equations and development
evidence, including unsuccessful or superseded discretizations. Its
historical residuals are not an instruction to refine indefinitely.

The full-history check also identifies an **initial-compatibility issue**:
an abrupt change of Hall/Pedersen ratio gives a finite footprint electric
jump when the magnetic state is still the old equilibrium. Its leading
amplitude is independent of cap refinement. This is distinct from both
the smaller later trace errors and the weak footprint convergence; see
:ref:`gap-startup-compatibility`. This is a spatial jump, not a prohibition
of a temporal step in E. The unchanged startup now has direct magnetic/
current continuity and time-integrated lower-Faraday checks; see
:ref:`gap-integrated-startup`. These finite tests do not establish the
complete singular magnetoquasistatic reconstruction.

The subsequent **time-integrated volume check does not pass** on the
cap-96 candidate; see :ref:`gap-integrated-volume`. Increasing the normal
continuation changes its residual substantially. An independent Newton
trace, without that harmonic cutoff, also finds an early-time seed
Faraday defect in the unchanged finite state. Thus the remaining error
cannot all be assigned to that cutoff. This does not disprove an
infinite-dimensional weak initial layer, but it prevents declaring this
finite candidate validated. Magnetic continuity, a good endpoint mapping
and the passing lower footprint subset do not waive this result.

The subsequent independent **state-space re-solves** now distinguish cap
and closed-region errors; see :ref:`gap-startup-state-refinement`.
At the difficult closed-region seed, increasing D from 192 to 768 reduces
the instantaneous 0.01-second residual by about 31 times. Increasing cap
degree from 48 to 192 reduces the 0.001-second cap residual by about
1200 times. Initial rates and some integrated/footprint diagnostics remain
nonmonotone. This is substantial evidence for a spatial representation
problem, not full acceptance and not a reason to discard startup.
Some small absolute reference residuals still exceed the intended
relative equation budget. A subsequent audit correction withdraws the
apparent deterioration under lower-field refinement: the diagnostic had
silently used a coarser Green quadrature than the assembly. With matched
quadrature, all four checked reference seeds improve under that refinement;
see :ref:`gap-shared-reconstruction-audit`. The early-time finite-state
defect remains. No uniform-convergence or complete-acceptance claim is made.
The next combined solve reaches C=192, D=1024 and lower current-field
degree 12288. It further reduces positive-time and accumulated startup
defects, but does not pass the early-time seed check; see
:ref:`gap-finer-startup-replay`. Its small total-history changes must
not be confused with convergence of their spatial or temporal derivatives.
Additional fixed latitude-band startup checks are now reported in
:ref:`gap-startup-latitude-bands`. They compare the two total solutions
against frozen pilot scales, including bands away from the footprints.
Small resolved residuals do not waive diagnostic-tail refinement or the
independent gap and interface checks.
The independent gap-loop check in :ref:`gap-startup-loop-transport`
largely reproduces its inherited seed error at coarse normal cutoff.
Sharper flux tests were nonmonotone under harmonic-cutoff refinement;
the degree-12288 seed check reached 2.36% of its fixed pilot scale
at 0.001 s. The subsequent cutoff-free vector-potential calculation
in :ref:`gap-newton-flux` reduces this four-patch maximum to about
0.009%, without changing the solution. That distinction identifies
a large evaluation error in the sharp flux measurement; it does not
erase the separate pointwise seed defects. The complete finer-gap
reconstruction is still unverified.
The subsequent controlled study in :ref:`gap-normal-test-space`
confirms that lower-potential rows enforce weak normal Faraday.
Refining only the closed-region state reduces the sampled 1 ms
neighborhood maxima by about 44 times. A smaller current-field
evaluation floor remains; this is convergence evidence, not full
pointwise or interface acceptance.
The analytic cubic corrections in :ref:`gap-current-cubic-tails`
subsequently reduce that evaluation floor without enlarging the state.
They do not remove the separate early-time closed-space error.
The subsequent endpoint-space experiment in :ref:`gap-closed-endpoint-space`
reduces that error with a small geometry-only enrichment. The exact local
benchmark there explains how an abrupt electric drive can generate a
narrow spatial layer without a magnetic-state jump. Neither result
certifies the remaining global reconstruction and interface gates.
Direct compact assembly in :ref:`gap-independent-endpoint-cutoff`
now permits independent projection-cutoff refinement without a larger
state vector. Three native re-solves reduce the footprint jumps;
independent spatial, energy and finite-area tests remain separate
from the small algebraic residuals.
The direct layer evaluator in :ref:`gap-direct-potential-field` now
removes the lower potential's SH-continuation cutoff without changing
the state. Independent analytic and Biot--Savart tests validate that
evaluator. Native same-state probes localize a sizeable continuation
error to the thin region above the sheet; this does not remove the
separate finite-state seed defect or by itself pass the gap equations.
The fixed-cutoff closed-space study in
:ref:`gap-fixed-cutoff-closed-refinement` reduces early seed and endpoint
normal-Faraday maxima by about 7.25 and 8.14 times, without reducing the
footprint electric jump. This separates two remaining resolution limits;
it is not full reconstruction acceptance.
The subsequent :ref:`gap-joint-endpoint-energy-refinement` reduces that
jump by about 3.36 times at fixed state count. Independent refinement
of the lower energy/work integration still changes the finest jump
by about 10%; the interface diagnostic is not yet integration-insensitive.
The conditional distributional transport argument in
:ref:`gap-distributional-transport` makes explicit why line sources in
the seed residual must also be checked.

The radial model has independent boundary replay and volume-equation
checks. The curved model has exact dipole benchmarks with nonzero
longitude-dependent current, symbolic identities, and native-driven
refinement tests of both total solutions, not only their difference.

Several later-time native checks support the selected equations away from
separating sheets, but do **not** certify the startup or a uniformly
accurate MAGE solution.
The tests identify spatial-resolution errors in the sheet and grazing
traces. They do not prove that every remaining defect has this cause or
establish Faraday equivalence for every singular weak solution. A small
magnetic-history change or ribbon-transport error does not eliminate the
inherited Faraday residual. The detailed results below retain local errors
as well as aggregate norms.

An independent equatorial enrichment now substantially reduces the upper
boundary error without changing the load law or fitting a correction to
the solution. See :ref:`gap-equatorial-trace-enrichment`. This does not
remove the separate ionospheric-trace error or complete the ordinary
curved input/result/restart workflow.

Reassembling the lower boundary with current-field degree 6144 and
re-solving both native histories also reduces, but does not remove, the
ionospheric Faraday and footprint-jump errors. This is a new solution,
not just a more accurate evaluation of the old trajectory; see
:ref:`gap-refined-inner-work-replay`.
Independent refinement of the regional potential subsequently reduces
the footprint jumps and a substantial part of the remaining local
Faraday error; see :ref:`gap-regional-state-refinement`. Bulk histories
are much less sensitive than these trace diagnostics.
The joint study in :ref:`gap-joint-field-trace-refinement` separates
field resolution from potential-space resolution and retains additional
near-footprint probes, where the errors are larger. Its degree-12288
lower-field re-solves further reduce off-interface residuals without
changing the boundary law. Footprint jumps need not improve with that
field refinement alone. Potential-energy quadrature, boundary-table
coefficients and diagnostic differences are checked separately.
Extending the independent harmonic tests also exposes sensitivity to
their integration rule. Composite quadrature avoids the collapsed-node
failure of a very high-order single rule, but equal cosine-coordinate
panels can alias unresolved polar oscillations into the tested band.
An independent manufactured-field check identifies this error, and an
angular cap coordinate substantially reduces it; see
:ref:`gap-angular-quadrature-check`. Doubling angular panels changes
each tested band's coefficient vector by less than 0.6% of its residual
norm in this replay. This is observed quadrature stability, not a bound
on the untested harmonic tail or certification of the complete model.
Direct fixed-width tests now also cross both native footprints using the
actual sheet electric law; see :ref:`gap-fixed-width-footprint-check`.
They improve with magnetic-field refinement and support accurate weak
balance at those specified scales. Their smallest residuals remain
sensitive to the separately evaluated normal-rate projection. They do
not certify pointwise interface continuity or every singular weak mode.
Checking the full saved history, rather than only its final sample, now
exposes a distinct startup defect in a small Fourier component. Independent
cap-potential refinement substantially reduces it; field refinement alone
does not. See :ref:`gap-footprint-history-check`. The cap-48 pilot fails
that acceptance check even though its later footprint residuals are tiny.

The ordinary curved ``Simulation`` workflow therefore remains guarded.
No density profile is needed to solve or numerically check the stated
inertia-free model; it would be needed to quantify its travel-time
approximation. Neither a new exterior fluid model nor fitted damping is
introduced to make the diagnostics pass.

Validation must distinguish four separate checks:

* Exact identities and manufactured solutions check signs, units,
  coordinate conventions and the implemented boundary law.
* Independent spatial tests include both total histories, normal Faraday
  at both boundaries, fixed-width footprint weak tests and interface
  jumps. They must not use only the evolving basis or only the correction.
* Quadrature, field representation, state-space resolution, time stepping
  and input cadence must be refined separately. A small linear-solve
  residual or energy balance cannot replace these checks.
* An application must specify its observables, spatial and temporal
  scales, and acceptable errors before calling a result validated.
  Agreement of two finite rules is evidence, not a rigorous tail bound.

The manufactured checks have explicit test tolerances. The native studies
below report measured errors; they have not yet met the complete
finite-scale contract in :doc:`gap_validation`. In particular, neither the
general singular electric-field reconstruction nor uniform trace convergence is
claimed. Development checkpoints referenced under temporary paths are not
yet a durable native replay archive.

Selected equations and meaning of consistency
---------------------------------------------

Here consistency means consistency of the **retained magnetoquasistatic,
linearized, inertia-free equations**, not of full Maxwell electrodynamics.
Ampere's law omits displacement current; Faraday induction is retained.
Neglect of gap inertia is a separate approximation. Neither approximation
requires the electric field to be continuous in time at an abrupt load
change. A finite temporal step in E changes the magnetic rate, not the
magnetic state instantaneously. These distinctions follow the usual
`magnetoquasistatic equations
<https://web.mit.edu/6.013_book/www/chapter3/3.2.html>`_.

For the chosen fixed-background, linearized, inertia-free gap, the magnetic
unknown is one solenoidal field b. Its coordinates include both boundary
normal fields and the current on each connected field-line segment,
including permitted separating sheets in the weak interpretation:

.. math::

   \nabla\cdot\mathbf b=0,\qquad
   \nabla\times\mathbf b=\mu_0\alpha\mathbf B_0,\qquad
   \mathbf B_0\cdot\nabla\alpha=0.

The two load laws use that same magnetic field:

.. math::

   \mathbf K={\widehat{\mathbf r}\times(\mathbf b^+-\mathbf b^-)
                    \over\mu_0},\qquad
   \mathbf E_I=R\mathbf K+\mathbf E_f,\qquad
   \mathbf g=-{\mathbf n\times\mathbf b\over\mu_0},\qquad
   \mathbf E_{M,t}=Z\mathbf g+\mathbf e_{\rm in}.

Here b-minus is the potential field below the ionosphere, E_f is the
prescribed ideal sheet drive, and n points out of the gap at its upper
boundary. R includes Pedersen and Hall resistance. Z is the chosen passive
tangential load, not an exact transparent magnetosphere. The incoming
datum is :math:`\mathbf e_{\rm in}=\mathbf E_{\rm MAGE,t}-Z\mathbf g_{\rm MAGE}`;
the native normal magnetic field is not an additional independent boundary
condition. The reference/correction interpretation is detailed in
:ref:`gap-boundary-contract`.

For an exact admissible test magnetic field v, the evolution equation is

.. math::

   (\mathbf v,\dot{\mathbf b})_H
      =-\int_I\mathbf K_v\cdot(R\mathbf K+\mathbf E_f)\,dS
       -\int_M\mathbf g_v\cdot(Z\mathbf g+\mathbf e_{\rm in})\,dS.

The H inner product is the magnetic-field integral divided by mu0 over
the gap and the potential region below it. This evolves the full magnetic
state; E in the gap is then reconstructed from ideality and the ribbon
integral of the full magnetic rate. It is not a separately evolved exterior
fluid state. For a solenoidal rate, exact ideal ribbon transport gives

.. math::

   \dot{\mathbf b}+\nabla\times\mathbf E=\lambda\mathbf B_0,
   \qquad \mathbf B_0\cdot\nabla\lambda=0,\qquad
   \lambda={\dot b_{r,I}+\operatorname{curl}_S\mathbf E_I\over B_{0r,I}}

at a nongrazing seed. Thus normal Faraday at the seed and both endpoint
load laws are essential; a small mapping error alone does not prove that
the remaining Faraday residual vanishes. The :ref:`weak existence and
reconstruction argument <gap-weak-wellposedness>` states the regularity
and completeness qualifications, including the singular junction.

A finite approximation needs independent force-free, Faraday, interface
and energy checks. In particular, the identity above does not authorize
dropping the volume residual of an approximate magnetic test field.
The measured numerical errors below are not additional damping, smoothing
or new constitutive assumptions. Conversely, reducing them does not
validate neglect of gap inertia or bound a singular point value.

Interface Faraday checks
~~~~~~~~~~~~~~~~~~~~~~~~

Allowing a magnetic current sheet does not allow an arbitrary tangential
electric-field jump. For a fixed interface with unit normal
:math:`n_\Sigma`, finite one-sided traces give the distributional identity

.. math::

   \nabla\times\mathbf E
      =(\nabla\times\mathbf E)_{\rm pieces}
       +n_\Sigma\times[\mathbf E]\,\delta_\Sigma.

If :math:`\dot b` contains no matching surface delta, Faraday requires
:math:`n_\Sigma\times[\mathbf E]=0`. A finite jump in b can support
a surface current through Ampere's law; that is not a compensating
surface delta in its time derivative at a fixed interface. More singular
traces require the weak formulation itself, not assumed pointwise limits.

An independent negative control in ``tests/test_dynamic_normal_cusp.py``
sets :math:`\dot b_r=0` and
:math:`E_\phi=E_0(1+\cos\phi+2\sin\phi)/\sin\theta` inside the closed
band, zero on the caps. Its radial curl is zero at **every off-interface
point**, yet its distributional curl has opposite footprint line sources.
The fixed-width weak tests recover both sources with their independent
analytic signs and magnitudes, for 2- and 5-degree half-widths. The
companion smooth manufactured history checks cancellation of a nonzero
normal rate and electric curl. Neither test assumes that native interface
errors are already acceptable.

.. _gap-boundary-replay:

Independent boundary replay and input cadence
---------------------------------------------

The validation strategy follows the useful distinction in
`Tarr et al. (2024), sections 4--7 <https://doi.org/10.3847/1538-4365/ad0e0c>`_:
prescribe only the exterior information allowed by the equations, then
test whether an independently known interior evolution is recovered.
Their full-MHD characteristic system is not imported into the inertia-free
gap. It neither supplies a missing gap density nor proves this reduced
model's closure or grazing regularity.

``tests/test_boundary_replay.py`` supplies an independent radial benchmark
with **three** magnetic coordinates for one zonal harmonic:

.. math::

   b_r(a)=qY_{\ell0},\qquad b_r(R)=zY_{\ell0},\qquad
   \mathbf b_T(r)=\frac{a}{r}T\,\widehat r\times\nabla_\Omega Y_{\ell0}.

Both normal fields respond; the lower field is regular potential, and
the gap potential has regular and irregular solid-harmonic branches.
The background is outward radial, with field strength proportional to
``r**-2``. Write ``N=ell*(ell+1)``, ``C=(2*ell+1)/N``, and

.. math::

   b_r(r)=[A(r/a)^{\ell-1}+B(r/a)^{-\ell-2}]Y_{\ell0},\qquad
   B=q-A,\qquad
   A=\frac{z-q(R/a)^{-\ell-2}}
           {(R/a)^{\ell-1}-(R/a)^{-\ell-2}}.

Here A and B are scalar branch coefficients, not extra states. If
``E_t=e*grad_Omega(Y)+w*rhat cross grad_Omega(Y)``, the sheet jump,
``E=etaP*K+etaH*K cross rhat``, and the full upper impedance give

.. math::

   e_I=\frac{-\eta_PT-\eta_HCB}{\mu_0},\qquad
   w_I=\frac{-\eta_PCB+\eta_HT}{\mu_0},

   L_M=\frac{A}{\ell}(R/a)^{\ell-1}
       -\frac{B}{\ell+1}(R/a)^{-\ell-2},\qquad
   e_M=v_A\frac{a}{R}T+d_e,\qquad w_M=-v_AL_M+d_w.

Surface Faraday and the toroidal ribbon equation then independently give

.. math::

   \dot q=\frac{N}{a}w_I,\qquad
   \dot z=\frac{N}{R}w_M,\qquad
   \dot T=\frac{a e_I-R e_M}{a(R-a)}.

The oracle solves these scalar equations, samples physical E and B, and
passes **only** ``E-Z*g`` to the replay. The replay instead builds its
operator from spherical magnetic reconstruction, volume energy quadrature
and boundary work. Checks cover degrees one and two, both backends,
materialized and unmaterialized maps, off-grid B, full volume Faraday,
Ampere and divergence, and one-way load changes with unchanged driving.
There is no fitting of a numerical equation residual. This verifies the
full-load radial benchmark, not the separate restricted two-state radial
``Simulation`` model or the general curved MAGE model.

A second oracle uses a smooth sinusoidal drive and independent adaptive
integration of the scalar equations. Holding sampled input piecewise
constant produces approximately first-order convergence when its interval
is halved. Tight adaptive and exponential integration agree for the
**same held input**; more integration steps do not restore missing input
information. A constant incoming drive can be replayed exactly even when
the sampled responding E and B vary substantially.

The native reconstruction script has an optional additional diagnostic::

   python scripts/tools/check_mage_reconstruction.py ... \
       --input-cadence-strides 2 4

Supply its usual reference, table and resolution arguments in place of
``...``. This discards every other/every fourth input knot without refitting
the input, changing the initial state, moving output times or dropping the
final history endpoint. Each reference/response report records the actual
retained timestamps, absolute trajectory differences in ``sqrt(J)`` and
differences relative to the full-cadence peak magnetic-energy norm. A
separate exponential-versus-implicit-Radau comparison uses the complete
input history and records its numerical tolerances. These tolerances
control integration accuracy; they add no physical damping or smoothing.
The adaptive absolute tolerance is scaled to the full-cadence peak
magnetic-energy norm. This avoids requesting sub-roundoff cancellation
accuracy for small components of a large equilibrium; both the actual
tolerance in ``sqrt(J)`` and the measured integration difference are saved.

Replaying the saved native ``m<=1`` latitude-varying load case with 1900
coordinates (inner degree 192, cap degree 48, outer degree 192, current
degree 48; fixed input SH20) gives a concrete example. The original input
times are 64800.45905135, 64810.01267382 and 64820.01692924 seconds.
Dropping the middle snapshot while retaining the same five output times
changes the reference and response trajectories by 0.687696% and
0.688434% of their full-cadence peak magnetic-energy norm. Independent
Radau/exponential differences are only 3.34e-12 and 5.88e-12 in the same
relative norm. These are trajectory-norm differences, not fractional
changes in magnetic energy. This short coarsening experiment does not
establish the accuracy of the original roughly ten-second input cadence,
the newer ``m<=3`` space, or pointwise fields near the grazing boundary.

Keep four distinct questions separate:

* **Equation accuracy:** force-free reconstruction, Faraday, interface
  conditions, and energy balance under spatial/numerical refinement.
* **Input compatibility:** field frame, surface, frozen background,
  ideal grazing trace, native Faraday disagreement, and input-fit loss.
* **Driving resolution:** sensitivity to input cadence with the other
  choices fixed. Coarsening is not an error bound against unobserved
  sub-cadence driving, even when its measured difference is zero.
* **Physical approximation:** sensitivity to the exterior termination
  and the regime where neglected gap inertia is appropriate.

The cadence audit does not repair incompatible native inputs, certify
unresolved grazing derivatives, or enable the guarded curved workflow.

Independent non-axisymmetric current and volume induction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The curved checks now include a non-axisymmetric field with a known
**nonzero full current**, not only a rotating potential field or an
axisymmetric twist. Write :math:`s=\sin\theta`, :math:`c=\cos\theta`,
:math:`D=\log\tan(\theta/2)+c`, and let A(t) have units T m cubed:

.. math::

   \mathbf b={A\over2r^3}
     \begin{pmatrix}s^2\sin2\varphi\\-sc\sin2\varphi\\-sc^2\cos2\varphi\end{pmatrix},
   \qquad
   \mathbf E={\dot A\over2r^2}
     \begin{pmatrix}-s^2D\cos2\varphi\\2scD\cos2\varphi\\s(c-2D)\sin2\varphi\end{pmatrix}.

Direct differentiation gives

.. math::

   \nabla\cdot\mathbf b=0,\quad
   \nabla\times\mathbf b={A s^2\cos2\varphi\over r^4}
       (2c,s,0),\quad
   \mathbf E\cdot\mathbf B_0=0,\quad
   \nabla\times\mathbf E=-\dot{\mathbf b}.

Thus :math:`\alpha=A\psi\cos2\varphi/(\mu_0 M^2)` is constant along
each dipole line. Its current coordinates fit exactly: the closed
polynomial is constant and the cap polynomial is u, cancelling the
coordinate's 1/u factor. No separating sheet is present. Both Fourier
phases are reconstructed through the actual current basis, radial Green
integral and normal-field continuation, including both boundaries.
Independent spatial derivatives and ribbon reconstruction recover the
explicit E. A deliberately incompatible sheet E is also tested: its
nonzero Faraday residual propagates along B0 and is not hidden by a
small mapping error. Both array backends pass.

The polar logarithms have finite electric-field limits and integrable
energy, but not uniformly smooth derivatives. The derivative probes are
off-axis. This is an exact gap-field benchmark, not a claim that this E
satisfies an arbitrary unforced ionospheric load or validates native input.

``check_mage_reconstruction --interior-faraday`` now checks the total
reference, total response and their correction together, with a separate
rate normalization for each. It retains these three axes in the field
samples; no subtraction can conceal a shared total-field defect. Relative
Faraday errors are also reported per probe, using each probe's own rate
norm. An exactly zero rate has no relative error, rather than an artificial
denominator floor.

The shell Neumann Green function uses an algebraically identical
factorization into bounded solid-harmonic ratios. ``expm1`` evaluates its
small boundary differences without shifting the radii or imposing a
tolerance. Symbolic comparison verifies the factorization; numerical
tests check reciprocity, exact zero Neumann traces and the unit source
jump, including high degrees and a shell only 1e-7 thick in normalized
radius. This is a numerical evaluation improvement, not a modification
of the differential equation or boundary condition.

Implemented scope
-----------------

The radial, stationary, spatially uniform Alfvén load is integrated into
``Simulation``. It evolves two independent magnetic fields: induced radial
field ``induced_Br`` and ``toroidal_magnetic_potential``. Both are coefficients
in tesla. The latter determines the current just above the ionosphere,
``boundary_jr = RI/mu0 * laplacian(T)``. This current is evaluated at **RI**;
for a radial field its value at RM is smaller by ``(RI/RM)**2``.

The default, ``alfven_speed=None``, retains the existing algebraic FAC model.
Setting a positive scalar speed enables the radial model and requires a
radial main field, mean-free SH space, finite RM, and no interhemispheric
constraint or toroidal-potential regularization. Dipole and MAGE geometries
are rejected explicitly; they are not approximated by radial geometry.

``DipoleGap`` now assembles the local dipole-current space, complete gap
magnetic field, magnetic-energy metric, sheet loads and oblique upper load.
``prepare_gap_evolution`` advances this assembled model, including changing
prescribed outer Br. NumPy/JAX tests check surface Faraday, total magnetic
energy including the prescribed field, both ribbon components, and input
interval timing. This is an **experimental, low-level curved-gap workflow**,
not yet a dipole/MAGE ``Simulation`` mode or a fully converged MAGE model.
Its optional junction-current Fourier coordinates are incorporated
in the same field, energy, forcing and evolution maps; they are separate
from finite volume alpha. This includes longitude-dependent sheets.
The continuous layer's energy is integrated without squaring singular
quadrature sources. General MAGE evolution still fails the spatial
acceptance checks below. The :ref:`radial reconstruction audit
<gap-convergence-audit>` also finds finite spaces with unforced physical
energy growth despite decaying eigenmodes. Better radial cell placement
removes that defect in some tested spaces; a larger current space again
shows growth and unresolved native ribbons. A solved work identity is not a passivity or
convergence certificate.
The :ref:`continuum energy argument <gap-weak-wellposedness>` separates
existence of a weak magnetic evolution under stated hypotheses from
its electric-field reconstruction and convergence of these finite maps.
The former exterior-volume prototype is no longer part of the package or
of the implementation plan.

A separate :ref:`continuous-current reconstruction experiment
<gap-continuous-native-check>` improves the native-sector ribbon residuals
substantially while keeping the boundary laws unchanged. It uses a fixed
physical current source, evaluated independently of its SH cutoff, and
:ref:`topology-aligned potential traces <gap-regional-traces>`.
An optional exact footprint constraint tests the fixed-resistance-ratio
benchmark; the latest runs recover close matching without that constraint.
This experiment is not yet an accepted curved-gap model, and the
production guard remains in place. The historical experiments below
distinguish these numerical approximations rather than representing
successive changes to the physical boundary law.

A :ref:`boundary-first axisymmetric audit <gap-boundary-first>` now
identifies a separate restriction: the finite current space pairs the
separating half-sheets and balances the integrable cap currents alone.
Even a degree-one Hall-driven input can require distinct grazing limits
of the two cap magnetic fields. One explicit weak-current enrichment
removes the leading reconstruction obstruction in that controlled case.
It is available only in the reconstruction experiment; the full
Hall-coupled, non-axisymmetric evolution remains unvalidated.
The :ref:`longitude-dependent extension <gap-grazing-fourier>` substantially
reduces the native interface and cap-ribbon errors. The
:ref:`analytic boundary-tail audit <gap-boundary-asymptotics>` now identifies
and evaluates the leading sheet/cusp singularities instead of asking a
truncated SH sum to reproduce their derivatives. This substantially reduces
the previously large local residual; full volume/energy and spatial
convergence remain separate acceptance requirements.

The completed native m<=1 latitude-varying experiment uses continuous
currents, regional potential traces and an :ref:`independent surface-current
energy integral <gap-surface-current-energy>`. With outer-potential degree
192 and :ref:`angularly refined ribbon quadrature
<gap-ribbon-angular-resolution>`, its ribbon errors are **0.000281% on
cap lines and 0.0000873% on closed lines**, relative to the required
inductive change. The sampled local Faraday errors are larger: about
0.0173% and 0.00417% at the two cap ends, and 0.0496% and 0.0454% at
the conjugate ends. Sampled interior current misalignment is 0.0170%.
These are errors for this particular forcing/load change, not general
accuracy bounds. The histories use independent Pedersen/Hall changes
and no projected state or explicit footprint constraint.
The :ref:`retained input through m=3 <gap-native-three-orders>` has now also
passed the independent interior-E mapping check: its actual sampled
Faraday residual for the response-minus-reference correction is 0.0189%,
while disagreement with the residual
transported from the sheet is 2.75e-9 relative to the magnetic rate.
The nonzero boundary error remains explicitly reported. The total-field
boundary check below is stricter than judging the correction alone.

The earlier common-scaling benchmarks below have different signal sizes
and larger local relative errors. Their low-order ribbon diagnostics
also need independent angular refinement near apices; small endpoint
errors alone are not an acceptance certificate. General load and space
convergence still require verification. None of these results validates
the older finite-cell ``DipoleGap`` assembly or permits enabling its
production path.

``DipoleGap(..., outer_normal="dynamic")`` now incorporates the full
local impedance with a responding outer Br. Its operators are prepared
once; ordinary Kompe integration advances the complete magnetic state.
The energy includes both normal traces and their cross term. The
prescribed-normal scalar experiment remains available for comparison.
This new option does not automatically enable a native MAGE run or
establish convergence of its approximate current reconstruction.

The ordered completion checks currently stand as follows:

1. The junction uses one solenoidal magnetic field for its boundary
   traces, interior and energy, with independent reconstruction tests.
2. The continuous-current/regional-trace experiment now has independently
   checked native m<=1 and :ref:`histories through m=3 <gap-native-three-orders>`,
   with both local and integrated residuals reported. Its current and
   junction energy share one positive field Gram, and normal-potential
   energy has an independent surface-current integral. These results
   do not validate the old finite-cell assembly, every state direction,
   or arbitrary higher-order inputs and time-dependent loads.
3. The tested finite evolution is physically energy-contracting. General
   junction regularity and local convergence at singular interfaces
   remain separate from that finite-space stability result; positive
   boundary power alone is insufficient. The :ref:`weak existence
   argument <gap-weak-wellposedness>` states its hypotheses explicitly.
4. Production curved-gap ``Simulation`` and restart integration remains
   deferred until those numerical checks pass.

Gap density is **not a required input or a missing closure** in this reduced
model. Negligible gap inertia is a declared physical approximation, as
distinct from the mathematical and numerical checks above. An optional,
application-specific estimate of its error would need a gap travel-time
estimate and the timescales of interest; upper-boundary density alone does
not provide that estimate. This does not prevent implementing or testing
the inertia-free equations. A finite exterior impedance is compatible
with an inertia-free interior: the load describes the excluded medium,
not an assigned propagation speed inside the gap. Magnetic energy and
inductance remain in the reduced equations even though plasma kinetic
energy and gap wave propagation do not.

An exact uniform, oblique-field half-space admittance is also available
as a Fourier/Laplace-domain ``LinearMap``. It is independently tested but
not yet a time-domain or curved-geometry boundary for these simulations.

The older curved-gap comparison model has a **prescribed normal magnetic
field and a memoryless scalar FAC/voltage load**. Its voltage and
current are algebraic functions of the existing magnetic state and the
prescribed incoming drive, not additional degrees of freedom. The operator
is prepared before integration. No exterior wave history, plasma evolution,
junction taper or extra regularization is introduced. This deliberately
omits waves returning through the excluded magnetosphere; it does not
promise a smooth continuation onto an exterior-connected dipole.

These models have different contracts:

.. list-table:: Supported boundary models
   :header-rows: 1
   :widths: 24 38 38

   * - Model
     - Available calculation
     - Limitation
   * - Radial ``Simulation``
     - Time evolution with a scalar shear load and an explicit poloidal
       magnetic boundary choice.
     - Radial geometry; not a general exterior wave response.
   * - ``DipoleGap``, prescribed normal
     - Experimental curved-gap evolution with prescribed outer normal
       field and scalar FAC/voltage load.
     - Does not allow a freely responding outer normal field or implement
       transparent conjugate transmission.
   * - ``DipoleGap``, dynamic normal
     - Full local E/B impedance and evolution of both normal traces,
       with no exterior states or history.
     - Chosen passive termination, not an exact transparent exterior.
       General curved-gap spatial convergence remains to be checked.
   * - Uniform half-space admittance
     - Exact linear shear/fast response in Fourier/Laplace variables.
     - No curved geometry, conjugate connectivity or time-domain coupling
       to MAGE.
   * - Slow half-space response
     - Causal magnetic-storage and electric-response maps, with the normal
       magnetic trace evolving through Faraday.
     - Explicit small-frequency approximation; not uniformly accurate near
       grazing and not installed in curved MAGE evolution.

.. _gap-boundary-contract:

Boundary contract: prescribed reference and physical correction
---------------------------------------------------------------

The intended one-way coupling keeps the external MAGE reference prescribed
while allowing a superposed ionospheric response. Write, in one fixed frame,

.. math::

   \mathbf b=\mathbf b_M+\delta\mathbf b,\qquad
   \mathbf E=\mathbf E_M+\delta\mathbf E.

Keeping MAGE unchanged means that :math:`\mathbf b_M,\mathbf E_M` do not
depend on the correction. It does **not** mean
:math:`\delta b_n=0`, or that all magnetic response outside the gap is zero.
For this intended coupling, the correction's normal magnetic field should
be allowed to respond to a compatible exterior boundary operator.
The ``outer_normal="prescribed"`` experiment instead prescribes the total outer
normal history, thereby fixing the correction's normal field too. That is
an additional, nontransparent magnetic constraint; it is not inferred from
the native reference's nearly constant inner-face magnetic flux.

This distinction has a finite effect even without FAC. For inner radial
field coefficient :math:`q_\ell`, imposing :math:`b_r(R_M)=0` multiplies the
poloidal sheet-current coefficient relative to decaying continuation by

.. math::

   \frac{1}{1-(R_I/R_M)^{2\ell+1}}.

At the short MAGE experiment's radii, :math:`R_I=6500` km and
:math:`R_M=9567.15` km, the factors for degrees 1, 2 and 3 are 1.45690,
1.16926 and 1.07161. These are transfer coefficients for the **same inner
radial field**, not predicted fractional changes of the entire MAGE current.
``test_fixed_normal_response_changes_the_poloidal_sheet_current`` compares
the two traces using the actual magnetic reconstruction.

The existing scalar relation

.. math::

   \delta J=Y_A\delta\phi

is a passive FAC/voltage load. It is not a specification of every component
of an outgoing magnetic perturbation. For example, on a Cartesian surface
with :math:`\mathbf n=\hat z`, let
:math:`\widehat{\mathbf B}_0=(s,0,c)`, :math:`s^2+c^2=1`, :math:`c>0`, and

.. math::

   \phi=V\cos(ky),\quad
   \mathbf E=(0,Vk\sin(ky),0),\quad
   \mathbf b=(-c E_y/v_A,0,0).

These boundary traces satisfy the scalar load with :math:`\chi=0`, ideality,
and :math:`b_n=0`. Their outward Poynting flux equals the positive scalar
load power. Nevertheless,
:math:`C_{\rm in}=\mathbf E+v_A\widehat{\mathbf B}_0\times\mathbf b=s^2\mathbf E`.
The independent NumPy/JAX test checks this counterexample. Passivity is not
a proof of a purely outgoing vector characteristic.

Full local impedance with a responding normal field
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The simple terminating model is

.. math::

   g=-\mathbf n\times\mathbf b_t/\mu_0,\qquad
   E_t=Zg+e_{\rm drive},\qquad
   e_{\rm drive}=E_{M,t}-Zg_M.

Thus :math:`\delta E_t=Z\delta g`: the load acts on the correction,
and MAGE remains prescribed. Do not additionally set :math:`b_n=b_{M,n}`.
Surface Faraday evolves the total normal trace; subtract the reference
when reporting its correction. Native E and B must use the same surface,
frame and stationary background. A boundary reference alone does not
define a reference field throughout the gap.

The additive drive must itself have an ideal-compatible grazing trace:
:math:`e_{\rm drive}\cdot B_{0t}=0` at tangency, with a bounded normal
ideal extension where required. The impedance does not repair incompatible
input. Native :math:`-v\times B_{\rm total}` is not automatically
perpendicular to the chosen frozen :math:`B_0`; measure this discrepancy
rather than silently projecting it away.

A positive scalar impedance works for a radial reference. On a dipole
sphere, however, ideality requires :math:`E_t\cdot B_{0t}=0` where
:math:`B_{0n}=0`. ``alfven_impedance_operator`` uses the simple geometric
tensor obtained from the nongrazing, zero-tangential-wavenumber limit:

.. math::

   h=\mathbf B_0/|\mathbf B_0|,\quad c=h\cdot n,\quad
   t=h-cn,\quad C=|c|,\qquad
   Z=\mu_0v_A\left[I_t-\frac{tt^T}{1+C}\right].

The speed may be constant or derived from supplied frozen boundary
plasma parameters. The geometry is not an extra fitted parameter.
The tangential eigenvalues are :math:`\mu_0v_A C` along t and
:math:`\mu_0v_A` across t. The operator remains finite at grazing,
where it is semidefinite and does not constrain one magnetic direction.
We apply it directly, without an inverse, cutoff or displaced equator.
Numerically, the equivalent positive form avoids subtracting nearly equal
terms to obtain the small eigenvalue along t:

.. math::

   w=n\times h,\qquad
   Z=\mu_0v_A\left[C I_t+\frac{ww^T}{1+C}\right].

For :math:`c\ne0`, ideality of the **total driven field** gives

.. math::

   E_n=-\frac{t\cdot E_t}{c}
      =-\mu_0v_A\operatorname{sign}(c)t\cdot g
       -\frac{t\cdot e_{\rm drive}}{c}.

The first term alone is the homogeneous-load contribution. A bounded
normal extension additionally requires :math:`t\cdot e_{\rm drive}=O(c)`;
merely assigning zero at the tangent circle is not enough. Finite
one-sided limits require the corresponding traces to have limits and
need not agree across that circle. At exact tangency, ideality constrains
the tangential field, not :math:`E_n`; the displayed division is not used
there. This is a weak boundary law, not a guarantee of a continuous
pointwise electric field.

``tests/test_symbolic_physics.py`` proves the two tensor forms and the
driven normal-field identity algebraically. NumPy/JAX tests check the
small eigenvalue for both polarities down to :math:`|c|=10^{-12}` in an
aligned frame, as well as rotation covariance, passivity and exact
grazing. No eigenvalue floor is introduced.

The magnetic state is :math:`y=(x,z)`, with x the existing inner-normal
and current coordinates and z the outer-normal coefficients. No exterior
degrees of freedom are added. The existing magnetic continuations supply

.. math::

   H=\begin{pmatrix}H_{xx}&H_{xz}\\H_{xz}^T&H_{zz}\end{pmatrix},\qquad
   K=[K_x,K_z],\qquad G=-\mathbf n\times[B_x,B_z]/\mu_0.

With sheet and outer physical-area metrics :math:`S_I,S_M`, assemble once:

.. math::

   (H+C)\dot y=-K^T S_I(RKy+E_f)-G^T S_M(ZGy+e_{\rm drive}).

Here :math:`C` retains the volume work of the connected-current
reconstruction's horizontal divergence-free curl error, as derived below.
It vanishes for an exactly field-aligned space. It is not an additional
energy metric, damping term, or fitted ribbon constraint.

The same solve retains Faraday's law at both normal traces. The complete
energy :math:`U=y^THy/2` obeys

.. math::

   \dot U=-(Ky)^TS_I RKy-(Gy)^TS_M ZGy
           -(Ky)^TS_I E_f-(Gy)^TS_M e_{\rm drive}-y^TC\dot y.

Hall antisymmetry does not heat the sheet. For zero drive both loads are
passive, but finite-space volume work can have either sign; the two
passive loads alone do not prove stability of the corrected discretization.
All currents remain connected along their dipole segments;
even a closed segment's global magnetic field can interact with the
upper surface. There is no additional conjugate port or ribbon fit.

For an already specified geometry and sheet resistance, the script path is:

.. code-block:: python

   from kompe.math import get_array_module, prepare_linear_evolution
   from pynamit.simulation.electrodynamics.alfven import alfven_impedance_operator
   from pynamit.simulation.electrodynamics.dipole_gap import DipoleGap

   xp = get_array_module()
   gap = DipoleGap(
       currents, basis, grid, shell_edges,
       current_quadrature_order=24, radial_quadrature_order=6,
       outer_normal="dynamic",
   )
   # B0_M and outward_normal: spherical (r,theta,phi), shape (3,N).
   Z = alfven_impedance_operator(B0_M, mass_density, outward_normal)
   ops = gap.impedance_evolution_operators(sheet_resistance, Z)
   # The reference arrays and g_M use the same surface/frame/background.
   drive = E_M_t - Z(g_M)
   forcing = ops["electric"](E_wind) + ops["boundary_electric"](drive)
   advance = prepare_linear_evolution(ops["state"], forcing, method="exponential")
   states = xp.concatenate(list(advance(initial_state, times)), axis=-1)
   outer_Br = gap.outer_Br_operator(states)
   B = gap.field_operator(grid, gap.inner_radius)(states)

This example has fixed coefficients and drive. Split integration at
physical input knots, using the existing correction integrator when an
interior reference state is supplied. Its reference residual must not be
dropped. No production MAGE default is changed by this low-level option.

The tests independently check the full solid-harmonic energy, both normal
Faraday equations, Poynting flux, nonzero outer response to inner fields,
and one-way reference evolution on NumPy/JAX. Those checks establish the
assembled equations, not convergence for arbitrary curved-gap forcing.
Independent axisymmetric tests also verify the integrated torsional
(:math:`\psi`) ribbon with Hall coupling, and the pointwise poloidal
(:math:`\phi`) ribbon for a Hall-free, bandlimited normal-field state.
For a 20-second torsional history, refining from 3 to 6 to 12 current
cells per region reduces finite-twist error against the analytic
line-inductance solution from 0.731% to 0.285% to 0.140%. The junction
current is retained explicitly, not smoothed. General current alignment,
ribbon residuals and grazing-interface convergence remain separate
acceptance tests.

.. _full-impedance-acceptance:

Nonaxisymmetric and native-input acceptance checks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Status: the local full-impedance option remains experimental.** The
SH-reconstruction results below record the limitation that motivated the
direct toroidal reconstruction described at the end of this section.
They do not establish convergence for a native MAGE history.
They distinguish input approximation, magnetic/current reconstruction,
field-line induction and time integration rather than treating energy
stability as a certificate for all four.

``scripts/tools/check_gap_impedance.py`` starts from fixed, smooth,
longitude-dependent current and normal magnetic fields. It independently
integrates both ribbon covectors on nine fixed cap/conjugate lines, using
the full magnetic rate, including both normal-field contributions. It
also compares reconstructed curl(B)/mu0 with the specified alpha*B0 on
three interior spheres. Diagnostic quadrature is split at radial cell
boundaries; the probes remain away from grazing and junction interfaces.
The two covectors have different units and are never combined into one
norm. Raw values and absolute electric residuals accompany relative errors.

At fixed current polynomial degree 2, magnetic/radial refinement gives:

.. list-table:: Endpoint electric-field residual, relative RMS
   :header-rows: 1

   * - Magnetic SH degree / radial cells
     - Cap lines
     - Closed lines
   * - 8 / 16
     - 3.50%
     - 23.7%
   * - 16 / 32
     - 1.43%
     - 16.2%
   * - 32 / 64
     - 0.624%
     - 2.83%
   * - 64 / 128
     - 0.317%
     - 2.16%

This is useful improvement, but not convergence of the full evolving
current space. At the finest setting the current-rate reconstruction
errors on the three probe spheres are 20.5%, 24.2% and 71.3%; the
perpendicular-current fractions are separately 3.58%, 2.57% and 6.80%.
Incorrect current amplitude and departure from field alignment are
different defects. Increasing the current degree to 4 with magnetic
degree 16 and 32 radial cells raises the closed-line electric residual
to 68%. Removing the junction coordinates does not cure it. Doubling
source/ribbon quadrature changes the coarse residual by less than
0.0003 percentage points, so diagnostic integration is not the dominant
error. Reproduce the fixed-current sequence with:

.. code-block:: bash

   python -m scripts.tools.check_gap_impedance \
     --resolution 8,2,16 --resolution 16,2,32 --resolution 32,2,64
   python -m scripts.tools.check_gap_impedance \
     --resolution 64,2,128 --order 48

The independent analytic voltage
:math:`V=V_0\sqrt{a/r}\sin\theta\cos\phi` is constant along dipole
lines. Its full electric gradient is ideal and curl-free, and applying
its exact sheet and upper traces produces zero magnetic rate on both
backends. This tests the source signs and the electrostatic nullspace,
not the homogeneous impedance sign or arbitrary evolving currents.
The separate torsional/poloidal benchmarks and boundary power tests
check those sign conventions.

``scripts/tools/check_mage_impedance.py`` makes the native experiment
explicit. It uses the true inner MHD face radius, a fitted ReMIX
convection potential, and reconstructed tangential perturbation B from
GAMERA cells. It subtracts the saved split background before radial
extrapolation. These are declared boundary reconstructions, not exact
native edge EMFs or a measured native gap interior. Both magnetic
Helmholtz parts enter the affine drive. The first-cell mean density and
Boris parameter supply a frozen load; they do not establish the
inertia-free gap's transit-time separation. The initial reduced model
equilibrium is evolved under the same drive before and after raising
both sheet conductances by 25%; their difference is the reported
correction, not a difference from a reconstructed native interior.

For the first three saved ``Gamera_Dong`` frames (steps 1098--1100),
:math:`a=6500` km and the actual outer radius 9567.15 km, the native
history spans about 19.56 seconds. The declared native potential mapping
zero-extends 13.82% of the boundary area. A fixed degree/order 6/3 input
fit loses 67.0% of potential RMS and 84.8% of tangential magnetic RMS in
the first frame. Thus this is a strongly filtered native-driven test,
not a faithful native prediction. Independent input refinements give:

.. list-table:: First-frame input-fit loss, relative RMS
   :header-rows: 1

   * - Input SH degree / order
     - Potential
     - Tangential B
   * - 20 / 3
     - 8.08%
     - 29.3%
   * - 32 / 6
     - 1.76%
     - 13.2%
   * - 48 / 6
     - 1.07%
     - 9.17%

Potential accuracy does not by itself establish electric-gradient
accuracy. The source fits use an explicit bandlimit and grazing
constraint, with no regularization or singular-value truncation.

With the input fit held at 6/3, refining normal, current, magnetic,
radial and quadrature resolutions separately changes the final sheet
correction by as much as 29% between consecutive settings. At normal
degree 18, current degree 6, magnetic degree 34 and 24 radial cells,
endpoint electric residuals are still about 6% on both cap and closed
probes. Increasing only the input degree from 6 to 20 at that setting
changes the final sheet-current correction by 78.6%, relative to the
higher-input result; cap/closed endpoint residuals become 85.5%/19.1%.
The coarse input was hiding unresolved structure. By contrast, DOP853
and exponential integration agree at roughly 1e-12 relative error,
and the discrete energy balance closes near roundoff. Changing the
cell-to-face magnetic extrapolation order changes the coarse-input
correction by about 1--2%, a separate input uncertainty.

Run the spatial and input checks separately so that their effects are
not conflated. Each command saves diagnostic JSON and field-history NPZ:

.. code-block:: bash

   python -m scripts.tools.check_mage_impedance /path/to/Gamera_Dong \
     --run-log /path/to/Gamera_Dong/volt-019.out \
     --ionosphere-radius 6500000 --output /tmp/impedance-spatial.json
   python -m scripts.tools.check_mage_impedance /path/to/Gamera_Dong \
     --run-log /path/to/Gamera_Dong/volt-019.out \
     --ionosphere-radius 6500000 --output /tmp/impedance-input20.json \
     --cases current_fine --input-degree 20 --radial-orders 1

These measurements used the boundary-only evolution, before retaining
the transverse-current volume work described below. They remain a
baseline, not validation results for the corrected evolution. The
leading concern was whether the magnetic reconstruction adequately
realized the evolving connected-current space. The weak formulation's
vanishing ideal volume work relies on field-aligned test currents;
an unresolved perpendicular curl component invalidates that cancellation
for the reconstructed field even when the assembled energy identity is
exact. The observed refinement pattern supports a spatial-resolution
limitation, but does not prove that every residual is truncation error.
Next acceptance requires converged current reconstruction and both
ribbon directions under sufficiently resolved, fixed input, including
controlled interface limits. Do not compensate by silently damping
currents, fitting a second electric field, or changing the boundary law.
No ordinary ``Simulation`` or MAGE default is changed by this experiment.

Direct reconstruction of radial-current magnetic fields
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The numerical comparisons in this subsection also predate the
``volume_induction`` correction. They isolate the earlier reconstruction
improvement; they must not be read as current corrected-solver results.

The large current error was primarily angular, not radial. In a
controlled singular-cap example, direct projection into degree-16 SH
already lost 68--74% of the sampled current. Increasing radial cells
from 16 to 128 barely changed it. The current is integrable but need
not be square-integrable, so a low-degree global expansion of that
current is a poor intermediate representation even when the magnetic
field is finite.

``DipoleCurrentBasis.toroidal_field_operator`` now integrates the current
directly at the requested radius. With spherical angular derivatives,

.. math::

   \mathbf b_T=\widehat{\mathbf r}\times\nabla_\Omega T,
   \qquad \Delta_\Omega T=\mu_0 rj_r.

For a Fourier order :math:`m>0`, writing :math:`x=\cos\theta` gives

.. math::

   L_m=\frac{d}{dx}(1-x^2)\frac{d}{dx}-\frac{m^2}{1-x^2},
   \qquad
   G_m(x,t)=-\frac{1}{2m}
     \left[\frac{1+\min(x,t)}{1-\min(x,t)}
           \frac{1-\max(x,t)}{1+\max(x,t)}\right]^{m/2}.

The source's polar factor cancels the singular denominators; the code
evaluates bounded ratios, including analytic pole limits. Cap integration
uses the upper-footpoint coordinate u, whose Jacobian cancels the 1/u
current factor. The axisymmetric part is the ordinary enclosed-current
Ampere integral. This removes both SH truncation and radial interpolation
from the toroidal field, without changing the current space, smoothing
it, or adding states. It recovers the prescribed radial current up to
quadrature accuracy. The remaining poloidal field still uses the
existing SH/radial Green functions, so full field alignment is still
an approximation requiring checks.

Setup retains only the horizontal divergence-free current projection
needed by that poloidal field. It no longer computes or stores an unused
radial SH projection. For explicit inspection,
``currents.projection_operator(basis, radii, component="radial", ...)``
remains available; the corresponding ``"divergence_free"`` component
is evaluated at radial-cell midpoints. A generic nonaxisymmetric
horizontal-current trace is not integrable on the outer grazing circle,
so requesting its SH projection exactly at the outer radius is an error,
not a shifted evaluation or a silently finite value.

Toroidal and poloidal fields are angularly orthogonal. Their magnetic
energies are integrated separately using the same fields used for
evaluation; the toroidal energy uses a weighted matrix product, not
the discarded SH reconstruction. An independent analytic singular-current
example checks radial quadrature refinement on four fixed shells against
direct integration of the magnetic field's square.
Pole values, both longitude phases, radial Ampere's law, batches,
adjoints and JAX application have independent tests.
Setup now reuses exact radius/colatitude pairs across longitudes and
applies the existing structured net-current constraint without expanding
its dense nullspace. Before the polynomial normalization change, a
degree-24/order-3, 1344-point CPU example decreased
from about 0.14 to 0.024 seconds; saved field arrays agree within
``1.2e-16``. This is a field-map setup benchmark, not a whole-simulation
or GPU speedup claim. No tolerance-based coordinate merging is used.
The normalized Jacobi basis needs different cap polynomials for each
longitude order. A separate degree-24/order-3/source-order-128 setup
costs about 0.16 seconds versus 0.074 seconds for the former Legendre
coordinates. This is a setup cost for the better-conditioned, identical
physical space; prepared map application is unchanged. Evaluating
orders on contiguous latitude arrays reduced the first Jacobi
implementation from about 0.39 seconds to 0.16 seconds.

The boundary quadrature must resolve the retained magnetic cusp.
``dipole_boundary_grid(currents, order, longitude_count)`` accepts a
``DipoleCurrentBasis`` directly. In a cap adjacent to the footprint
:math:`c=\sqrt{1-a/R}`, it uses :math:`|\cos\theta|=c+(1-c)t^2`
with the actual Jacobian. This is a change of integration coordinate,
not a change of current or a displaced interface. Patch-current grids
retain their existing partitioned Gaussian rule. The exact ideal
electrostatic null test again cancels at its original strict tolerance;
no additional electric-field projection is used.

The manufactured degree-8/current-degree-2 case improves its current-rate
errors from approximately 99%, 94%, 92% to 1.91%, 2.32%, 4.70% at the
three probes. Refinement tests check both endpoint ribbon directions
and current reconstruction, not only the improved radial component.
In the degree-20 native-input experiment at normal degree 18, current
degree 6, magnetic degree 34 and 24 radial cells, the sampled reference
and correction current errors fall from 73--97% to 0.7--2.1%. Its closed
endpoint electric mismatch decreases from 19.1% to 10.2%, while the cap
mismatch remains about 86%: resolving the reconstruction does not by
itself resolve the evolving current space or its imposed drive.

Use explicit, independently varied resolutions for further native checks:

.. code-block:: bash

   python -m scripts.tools.check_mage_impedance /path/to/Gamera_Dong \
     --run-log /path/to/Gamera_Dong/volt-019.out \
     --ionosphere-radius 6500000 --input-degree 20 --radial-orders 1 \
     --resolution 24 6 48 32 56 \
     --resolution 24 12 48 32 56 \
     --resolution 24 20 48 32 56 \
     --resolution 48 20 96 32 80 \
     --resolution 72 24 128 48 128 \
     --output /tmp/impedance-current-resolution.json

The five entries are normal-field degree, current polynomial degree,
auxiliary magnetic degree, radial cells and quadrature order. The input
fit stays fixed. With the same degree/order-20/3 input, increasing current
degree 6 to 12 to 20 at normal/magnetic degrees 24/48 reduces the cap
endpoint mismatch from 85.7% to 19.5% to 4.22%. Further magnetic refinement
gives:

.. list-table:: Native-driven residuals with direct toroidal reconstruction
   :header-rows: 1

   * - Normal / current / auxiliary magnetic degrees
     - Cap endpoint E
     - Closed endpoint E
     - Largest sampled state-current error
   * - 24 / 20 / 48
     - 4.22%
     - 11.5%
     - 1.05%
   * - 48 / 20 / 96
     - 0.951%
     - 2.54%
     - 0.645%
   * - 72 / 24 / 128
     - 0.316%
     - 1.00%
     - 0.353%

The first two cases use 32 radial cells, with quadrature orders 56 and 80;
the third uses 48 radial cells and order 128. Energy balance closes to
about 1e-13 relative error; the exponential and DOP853 histories agree
to 2e-11 in the first two cases and 1.1e-10 in the third. The final
sheet-current correction changes by 6.39%, inner Br by 12.0%, and
outer Br by 2.99% between the first two settings. This is substantial progress,
not full field-history convergence or a certificate at the interfaces.
These current errors concern the reference and correction states, not
their time derivatives. New diagnostic runs also test response and
correction rates, with separate column labels and physical units; a
small state-current error does not bound a Faraday-rate error.
The degree-20/3 input fit's previously reported losses also remain.
Native input fidelity, the transverse current residual,
and the junction field's finite-SH boundary versus double-layer interior
approximation remain separate acceptance requirements. Boundary samples
now have identical values whether queried alone or alongside interior
samples; fixing that query-batching error does not eliminate the finite
boundary/interior reconstruction discrepancy.

The diagnostic also reports absolute correction RMS and comparisons over
the complete saved history. Fixed five-degree bands surround the inner
connectivity footprints and the outer equator; these only partition the
comparison, not the solution. Each regional RMS uses its own area, while
all relative errors for a quantity share the peak global RMS of the finer
reference history. A wholly zero reference has no relative scale and is
reported as null, without a numerical floor.

For the first two cases above, the finer peak global correction RMS is
0.230 nT for inner Br, 0.0340 nT for outer Br and 0.724 mA/m for K.
Their maximum global differences over the saved history are 12.1%,
2.99% and 6.41%, respectively. The inner Br and K differences are not
confined to the interfaces: their bulk values are 12.3% and 6.61% on
the same global scale. These measurements strengthen the need for
continued spatial convergence checks; small absolute corrections and
exact discrete energy balance are not convergence certificates.

Between the second and third settings, whole-history global differences
decrease to 1.52% for inner Br, 0.785% for outer Br and 0.853% for K.
The corresponding bulk differences are 1.14%, 0.644% and 0.699%; in the
interface bands they are 2.96%, 1.67% and 1.50%, all on the same global
reference scale. The finest peak correction amplitudes are 0.230 nT,
0.0340 nT and 0.724 mA/m. This is improving field-history convergence,
not a direct error bound against the continuous equations.

The finest endpoint mismatches are 12.8 microvolt/m on upper-reaching
lines and 3.43 microvolt/m on closed lines. Those are small compared with
the *full* endpoint electric fields, but not necessarily with the
inductive correction. At this setting the two ribbon-covector residuals,
normalized by their respective endpoint differences, are 95% and 101%
on upper-reaching lines, and 31% and 91% on closed lines. Their absolute
residuals decrease under refinement, but the inductive mapping itself
has not yet converged on its own scale. Do not interpret the 0.316%/1.00%
full-field figures as equivalent accuracy for the induced response.
The same concern holds without covector units or coordinate scaling:
subtracting the noninductive transport of the starting E gives required
endpoint changes of 13.0 and 3.76 microvolt/m for cap and closed probes.
The residuals are 98.2% and 91.2% of those changes. The report therefore
retains the physical-vector inductive change and its own relative error,
alongside total-field errors. The small inductive correction is still
poorly resolved at these probes.

A fixed-state attribution does not identify the junction trace as the
dominant closed-line error: replacing its degree-48 boundary trace by
refined double-layer values changes the endpoint electric residual by
0.463 microvolt/m RMS, versus the observed 8.72 microvolt/m. Removing
that contribution alone leaves 8.42 microvolt/m. This does not bound the
effect of re-solving the coupled system. Exact equation-rate histories
are now saved for independent volume/ribbon attribution; differentiating
the sparse saved state history is not reliable for that purpose.

Native check with retained volume induction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Repeating the finest setting above with ``volume_induction`` enabled
keeps the same 1527 magnetic coordinates, native frames 1098--1100,
degree/order-20/3 input fit, boundary impedance and conductance change.
No damping or fitted ribbon constraints are added. The corrected energy
balance closes to 5.6e-15 relative error, the full induction equation to
2.0e-12, and exponential versus DOP853 histories agree to 1.6e-13.
The signed volume work reaches 1.96 kW; it accounts for the otherwise
missing energy term and is not labeled dissipation.

The exact rotating-dipole regression below verifies this term
independently, but the native mapping residual is **not resolved**:

.. list-table:: Corrected native endpoint mapping at the same resolution
   :header-rows: 1

   * - Connected lines
     - Absolute residual
     - Relative to full endpoint E
     - Relative to required inductive change
   * - Upper-reaching
     - 12.91 microvolt/m
     - 0.319%
     - 99.6%
   * - Closed
     - 3.395 microvolt/m
     - 0.992%
     - 104.9%

The required inductive changes are 12.96 and 3.235 microvolt/m.
For closed lines the psi-covector relative residual improves from 31.1%
to 3.26%, but the phi residual remains large. The largest sampled
current-reconstruction errors are 0.353% for states and 0.619% for rates;
these off-interface probes do not bound the full volume curl error.
Whole-history differences from the boundary-only solution are 0.345%
for inner Br, 0.535% for outer Br and 0.928% for sheet current, relative
to each corrected history's peak global RMS.

This is a same-resolution before/after check, before the coherent
junction reconstruction below, not a convergence study of that model.
It establishes that the missing work mattered
mathematically but was not the sole cause of the native discrepancy.
Further acceptance requires controlled spatial refinement and a coherent
junction reconstruction; neither the small total-field error nor the
accurate discrete work balance justifies claiming local gap consistency.

One solenoidal junction reconstruction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The junction now uses the same field at the boundaries, in the gap and
in its energy. It does not switch between a truncated Neumann field and
a double-layer field. Write the exact primitive as a surface Helmholtz
decomposition, with angular derivatives taken on the unit sphere:

.. math::

   \mathbf b_* = \mathbf b_T+\nabla_\Omega\psi,
   \qquad \operatorname{div}_\Omega\mathbf b_T=0.

For a nonzero cosine Fourier order m, put
:math:`t=\log\tan(\theta/2)`,
:math:`T=\operatorname{atanh}\sqrt{1-r/R}`, and :math:`A=a/r`.
The sine-phase potential amplitude is

.. math::

   \psi_m=\frac{A}{m}
   \begin{cases}
     1-e^{-mT}\cosh(mt),& |t|<T,\\
     e^{-m|t|}\sinh(mT),& |t|\ge T.
   \end{cases}

Its first angular derivative is continuous across the sheet, so
:math:`\mathbf b_T=\mathbf b_*-\nabla_\Omega\psi` keeps the exact
magnetic jump. Bounded exponential ratios give the polar limits without
displacing points. For the same finite SH projection :math:`P_N` in both
potentials, the numerical field is

.. math::

   \mathbf b_N=\mathbf b_T+\nabla_\Omega P_N\psi-\nabla\chi_N,
   \qquad \nabla^2\chi_N
      =\operatorname{div}(\nabla_\Omega P_N\psi),
   \qquad \partial_r\chi_N|_{a,R}=0.

This representation is solenoidal at finite degree. It retains the
sheet jump and radial/curl-free current exactly, subject to quadrature
and roundoff. Its remaining Ampere error is a horizontal divergence-free
current in the omitted SH degrees. It is not claimed to be locally
current-free at finite N; independent tests measure the predicted tail.

The junction degree contains every retained normal and volume-current
radial-field mode. Consequently its omitted current tail is orthogonal
to every trial :math:`\dot b_r`: it adds no volume-induction rows.
The existing volume-current rows still include their full pairing with
the retained junction radial field. Angular orthogonality also makes
the energy of this same field

.. math::

   \int|\mathbf b_N|^2 dV
      =\int|\mathbf b_T|^2 dV
       +\int|\nabla_\Omega P_N\psi|^2 dV
       -\int|\nabla\chi_N|^2 dV.

Adding poloidal degrees increases this energy towards the continuous
sheet value. A separate direct volume integral of :math:`\mathbf b_N^2`
checks the assembled metric. Independent finite differences check zero
divergence, the unsmoothed current jump and the remaining curl error;
the double layer remains a far-from-sheet reference, not a second
implementation selected by observation radius.

The field on the ideal current sheet itself has distinct one-sided
traces. Ordinary point evaluation does not select a prescribed trace
through floating-point region classification. In particular the
cap and closed approaches to the upper apex need not agree; no angular
tolerance or shifted coordinate is used to blend their jump.
At fixed nonzero Fourier order and finite poloidal degree, the remaining
curl defect can scale as :math:`(1-r/R)^{-1/2}` near the upper boundary
even off the sheet. The magnetic energy and weak current pairing are
finite, but an unweighted squared-current error need not be integrable.
Consequently fixed interior probes and magnetic-energy convergence do
not certify a bounded or globally square-integrable current error.

Independent gap-equation refinement
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The magnetic work identity alone is not an acceptance test for the gap.
For an independently reconstructed electric field, define the radial
Faraday residual

.. math::

   F_r=\dot b_r+\operatorname{curl}_\Omega\mathbf E/r.

Angular integration by parts gives the more general volume pairing

.. math::

   \int\mathbf E\cdot\delta\mathbf j_v\,dV
     =C_v\dot y-\int r^3D_v F_r\,dr\,d\Omega.

The second term vanishes for pointwise Faraday, not merely because the
assembled magnetic equation is solved accurately. A finite normal-field
space enforces the sheet equation after SH projection. Continuing its
actual sheet electric field along a dipole transports any unresolved
source as a residual parallel to the background field. This is a
discretization error to resolve, not additional damping or a new force.

A smooth nonaxisymmetric case uses independent inner and outer normal
fields, connected currents, junction amplitudes, Hall and Pedersen
resistances, and the full upper impedance. Refining the current space
at fixed normal degree 24 and 48 radial intervals reduces the endpoint
error relative to the required inductive change:

.. list-table:: Smooth-case endpoint checks at fixed off-interface probes
   :header-rows: 1

   * - Current degree
     - Upper-reaching lines
     - Closed lines
   * - 2
     - 0.386%
     - 1.570%
   * - 6
     - 0.0956%
     - 0.00326%

A separate Cartesian finite-difference check samples the full interior
Faraday equation on both cap branches and closed lines, including
their apices. With current degree 6 and auxiliary magnetic degree 24
held fixed, increasing the normal degree from 24 to 32 reduces its
relative residual from 1.31e-7 to 1.84e-9. The residual after subtracting
the independently measured, transported sheet source is 1.22e-11;
the electric-field component parallel to the background is at roundoff.
The radial quadrature and finite-difference steps are refined separately.
Automated regressions exercise these independent identities. These are
smooth-case results at stated probes, not global error bounds or proof
of convergence for the native MAGE forcing.

Native diagnostics therefore retain the total response and additionally
report the reference and induced correction at the initial right-hand
limit and final time. The signed ribbon residual is linear:

.. math::

   \mathcal R_{\rm response}
      =\mathcal R_{\rm reference}+\mathcal R_{\rm correction}.

The correction sheet field includes the change of resistance acting on
the reference current, even when the initial correction state is zero.
Its upper field has no shared native drive. Each residual is reported
with its own physical scale; a zero denominator is left undefined.
This split diagnoses reference projection error without subtracting it
from the reported total response or concealing it in a larger field norm.

Repeating native frames 1098--1100 with the canonical junction field,
normal degree 72, current degree 24, auxiliary degree 128, 48 radial
intervals and source quadrature 128 does not yet pass spatial acceptance.
The initial discrete reference equilibrium has practically zero rate
but endpoint residuals of 14.83 microvolt/m on upper-reaching lines and
4.041 microvolt/m on closed lines. These are spatial equilibrium errors,
not missing time-integration accuracy.

.. list-table:: Native correction alone, canonical junction reconstruction
   :header-rows: 1

   * - Time
     - Upper-reaching residual / required induction
     - Closed residual / required induction
   * - Initial right-hand limit
     - 0.272%
     - 100.0%
   * - Final
     - 101.6%
     - 96.9%

The final correction residuals are 2.519 and 0.780 microvolt/m.
Keeping the reference in the total response gives residuals of 12.93
and 3.350 microvolt/m, or 99.6% and 104.5% of its required induction.
Accurate discrete energy (4.84e-15), the assembled equation (1.21e-12)
and exponential/DOP853 agreement (5.07e-13) do not remove these spatial
errors. The largest phi-covector residuals occur at the sampled
footpoints within five degrees of the separating footprint.

With the former separate self/cross-energy quadratures, increasing only
current degree to 40 at the same other resolutions failed the
magnetic-energy rank/positivity check before evolution.
This failed construction is not a convergence result; no eigenvalue
clipping, state deletion or weakened rank criterion is applied.
The exception now reports its smallest eigenvalue and roundoff
threshold so negative quadrature error can be distinguished from
a small positive, unresolved magnetic direction.

Endpoint diagnostics also differentiate the actual boundary E with
fourth-order angular differences and report signed
:math:`\dot b_r+(\nabla\times\mathbf E)_r` separately at both endpoints.
An independently manufactured 30% defect checks the sign, scale and
component ordering. This distinguishes local surface-Faraday error
from merely checking the projected matrix equation against itself.

Holding current degree, auxiliary degree, radial intervals, source
quadrature and native inputs fixed, normal degree 128 gives:

.. list-table:: Normal-field refinement, final native total response
   :header-rows: 1

   * - Normal degree
     - Upper-reaching absolute residual
     - Closed absolute residual
     - Upper-reaching / required induction
     - Closed / required induction
   * - 72
     - 12.93 microvolt/m
     - 3.350 microvolt/m
     - 99.6%
     - 104.5%
   * - 128
     - 7.071 microvolt/m
     - 1.827 microvolt/m
     - 64.3%
     - 94.2%

The degree-128 correction alone has final residuals of 1.390 and
0.423 microvolt/m, or 94.5% and 48.8% of its required induction.
The initial cap correction improves from 0.272% to 0.149% on the same
relative scale. The final cap-footpoint radial Faraday residual is
0.250 nT/s RMS, while the radial-field rate there is only 0.00292 nT/s.
This differentiates an unresolved physical boundary curl from an
accurately solved finite matrix equation. The degree-128 discrete
energy residual is 5.63e-15, its equation residual is 2.61e-12, and its
exponential/DOP853 difference is 2.09e-11. This is evidence of spatial
improvement, not acceptance of the native model or a global error bound.

Current-space and energy quadrature must also be varied independently.
An axisymmetric audit uses exact Legendre flux antiderivatives and a
single positive field-line energy quadrature as its reference. At
degree 40 and the native radius ratio with 48 shells and angular order
128, the former assembly with four radial Gaussian nodes gave generalized
energy eigenvalues between 0.217 and 1.914 relative to that reference.
Sixteen nodes improved this range to 0.9995--1.0165. Near-canceling current/sheet combinations
are sensitive even when the normwise matrix difference is tiny.
A coarser eight-shell example actually loses positivity under separate
self/cross quadratures, while the independent reference remains positive.
This identifies a genuine quadrature failure mechanism, but does not
by itself identify the cause of the native order-three failed assembly.
The native diagnostic now exposes ``--radial-quadrature-order`` and
records it in each case; it does not silently select or relax it.

.. _gap-common-energy-quadrature:

Common energy quadrature and normal-trace resolution
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The connected-current/junction assembly now integrates their **combined
field** on a common positive quadrature. Write T and P for the toroidal
and poloidal field arrays, with volume-current and sheet columns together:

.. math::

   H_{\rm current+sheet}
      =\frac{1}{\mu_0}\int_V(T^T T+P^T P)\,dV.

Toroidal and poloidal sectors are angularly orthogonal. The toroidal
quadrature splits at the actual connectivity boundaries; the poloidal
products use exact SH norms without a volume-sized angular array.
Both sectors share radial nodes in :math:`c=\sqrt{1-r/R}`, split at
each reconstruction shell. Self and mixed terms therefore approximate
the same field norm, rather than subtracting separately approximated
large energies. No eigenvalues are clipped and no state is removed.

Positive quadrature does not by itself guarantee accurate weak magnetic
directions. Relative to the independent flux-antiderivative reference,
the degree-40 axisymmetric example above now gives generalized energy
eigenvalue ranges:

.. list-table:: Joint field Gram, 48 shells, angular order 128
   :header-rows: 1

   * - Radial nodes per shell
     - Smallest relative energy
     - Largest relative energy
   * - 4
     - 0.21454
     - 1.41447
   * - 8
     - 0.995447
     - 1.000306
   * - 16
     - 0.9999995
     - 1.0000092

The regression test also includes a degree-24/eight-shell example where
the former Gram had negative energy, and a fixed current/sheet
combination whose fields nearly cancel. Radial refinement must converge
in those weak directions, not just in the matrix norm. These tests
validate energy assembly; they do not establish local Faraday convergence.

The native degree-24/current, degree-128/normal case was rerun with
this common Gram and 16 radial nodes per shell. Its energy residual is
``2.48e-15``, equation residual ``1.68e-12`` and exponential/DOP853
difference ``2.02e-12``. The final total endpoint residuals remain about
7.070 and 1.825 microvolt/m: the energy repair does not resolve the
normal-trace error. This rerun also uses 12 ribbon nodes per radial
interval instead of six.

Before normalizing the current coordinates, current degree 40 failed construction: its smallest energy
eigenvalue is positive, ``1.68347e14 J/T²``, but below the declared
machine-rank threshold ``1.1758e15 J/T²``. No degree-40 trajectory was
therefore produced. Positive quadrature has not established a reliable
solve in those current coordinates; the rank criterion is unchanged.
The native diagnostic now saves every completed case's history before
attempting the next resolution, so a failed refinement no longer discards
the earlier field arrays. The report remains explicitly incomplete.

A bounded conditioning audit localizes the smallest degree-40 magnetic
direction almost entirely to the m=3 cap coordinates. Their upper-normal
current has polynomial weight :math:`(1-u^2)^m`; using ordinary shifted
Legendre coordinates gives a degree-40 weighted-current Gram condition
number of about ``1.93e8`` for m=3. Unnormalized shifted Jacobi
:math:`P_k^{(m,0)}(2u-1)` describes the **same polynomial space** and
reduces that weighted-current condition number to about 53.
In a separate toroidal magnetic probe the exact invertible coordinate
change raises the smallest dimensionless energy from ``7.72e-13`` to
``6.82e-12``. This identifies a promising conditioning remedy, not a
validated full coupled replacement by itself. The canonical basis now
uses normalized Jacobi cap modes and normalized Legendre closed modes,
as specified in :ref:`dipole-current-basis`. This is an invertible
change of coordinates, not a new current space or a filter. Independent
tests compare the full magnetic field, energy H, nonsymmetric volume
pairing C, both electric drives and evolved fields under the coordinate
change. The rank check has not been relaxed.
For the normalized cap modes, the same weighted-current Gram has
eigenvalues between 1 and :math:`2^{|m|}`; its condition number is
therefore at most 8 for m=3. This current-norm bound is not a bound
on the full coupled magnetic-energy condition number.

The full native case with current degree 40, normal/auxiliary degree
128, 48 shells, source order 128 and 16 radial nodes per shell now
completes in the new coordinates with that unchanged guard. It has
2647 states. Its energy residual is ``2.03e-15``, induction-equation
residual ``2.83e-14`` and exponential/DOP853 coefficient-history
difference ``8.38e-11``. These are finite-system checks, not spatial
error estimates. The final total ribbon residuals remain 6.266 and
1.853 microvolt/m in caps and closed lines, or 54.8% and 87.6% of
their respective required inductive changes. The correction alone
has residuals 1.393 and 0.4314 microvolt/m, or 88.9% and 48.6%.
Thus fixing the current coordinates removes the construction failure,
but does not establish gap convergence.

An independent replay evaluates the **actual saved response and rate**
from that degree-40 trajectory, without another equilibrium solve.
At the final saved time, doubling the split diagnostic quadrature from
256 to 512 nodes per latitude interval changes the largest normalized
five-degree footprint test from ``0.00172516471`` to
``0.00172514436 nT/s``. The angular :math:`H^{-1}` Faraday residual
depends strongly on the independently chosen SH test degree:

.. list-table:: Final-time residual, nT/s; state normal degree remains 128
   :header-rows: 1

   * - SH test degree
     - Diagnostic quadrature 256
     - Diagnostic quadrature 512
   * - 128
     - 4.17584e-8
     - 5.38911e-9
   * - 256
     - 0.00325586598
     - 0.00325585244
   * - 512
     - 0.00385910857
     - 0.00385909417

The normal-rate :math:`H^{-1}` norm is ``0.000470435669 nT/s``.
Thus the tiny retained-band residual masks unresolved higher modes;
quadrature agreement is not state-space convergence, and the tested
residual norm is still increasing with test degree. This is a surface
diagnostic, not an automatic bound on current-defect volume work:
the line-integrated test weights and endpoint discrepancies require
the separate accounting in :ref:`gap-residual-work`.
A subsequent normal-degree-192/current-degree-40 attempt ended with
exit status 137 and no result. The exit status alone does not establish
its cause, and no finer native trajectory is claimed from that attempt.
The subsequent resource audit removed dense diagonal-normal expansions
and the radius-by-full-state magnetic array from volume-work assembly.
The same radial nodes now contribute separately to the normal, current
and junction blocks. Exact-signature SH bases share their evaluations;
joint toroidal energy and diagnostic fields are evaluated in point
batches, retaining all nodes and current--sheet cross terms. Independent
dense angular pairings check every volume-work block. These are memory
changes, not reduced quadrature, filtering or a modified physical model.

The bounded-memory retry **completed** with normal degree 192, current
degree 40, current-field degree 128, 48 shells, source/boundary order
192 and 16 radial nodes per shell. The unchanged rank guard accepts
all 3543 states; setup took 731 seconds and the full native experiment
1753 seconds. Its energy residual is ``1.99e-15``, equation residual
``2.64e-14`` and exponential/DOP853 history difference ``6.59e-10``.
The optional shell resource timer could not query a sandboxed system
clock statistic; the Python diagnostic completed and its saved report
and histories were checked independently.

.. list-table:: Final ribbon checks after joint normal/quadrature refinement
   :header-rows: 1

   * - Solution
     - Upper-reaching residual, microvolt/m
     - Relative to its required induction
     - Closed residual, microvolt/m
     - Relative to its required induction
   * - Total response
     - 3.377
     - 36.3%
     - 0.7184
     - 55.6%
   * - Correction
     - 0.6200
     - 62.0%
     - 0.1673
     - 26.2%

On the identical comparison grid and saved times, maximum global
differences between the degree-128 and degree-192 correction histories
are 0.637% for inner Br, 0.133% for outer Br and 0.355% for sheet
current. Each uses the finer history's peak global RMS as its scale.
Near the interfaces these differences are 1.68%, 0.326% and 0.897%
on the same scale. Both normal degree (and hence junction poloidal
degree) and quadrature increased; this is not an isolated one-parameter
convergence study. The large remaining ribbon residuals do not justify
accepting the gap model on the basis of its small field-history changes.

The final footprint weak residual decreases to ``0.000429938 nT/s``
with diagnostic latitude order 289. At SH test degree 192 the angular
:math:`H^{-1}` residual is ``3.58e-8 nT/s``, but at independent test
degree 384 it is ``0.00248054 nT/s``; the normal-rate norm is
``0.000470487 nT/s``. These finite-test measurements still expose
unresolved higher modes, not a closed residual-norm error bound.
An independent replay of the saved rate and fields at diagnostic
order 512 gives a footprint residual of ``0.000429924 nT/s`` and a
degree-384 residual of ``0.00248053 nT/s``. Increasing the test degree
to 512 gives ``0.00273183 nT/s``. On that **same** degree-512 test
space and order-512 quadrature, the older normal-degree-128 trajectory
gave ``0.00385909 nT/s``. The tested weak residual decreases, but it
is not yet small relative to the normal-rate norm and its untested tail
remains unbounded by these measurements.

The diagnostic now also reuses its sheet/upper electric-drive maps
for the conductance change: only the resistance-dependent state
operator changes. A small native-like regression compares this reuse
with two full independent compilations. That final setup optimization
was made after the long retry started and is not part of its timing.

Saved connected-current diagnostics now declare
``current_coordinates='orthonormal-jacobi-v1'``. Old unlabelled raw
coefficient arrays must not be interpreted in this convention. The
normal-trace diagnostic rejects such files; regenerate the native run
instead of relabelling its coefficients. Field-only historical
diagnostics remain useful, but historical state arrays are not restarts
in the new coordinates.

Separately, the initial native reference states above were decomposed
before evaluating their sheet curls. Fourth-order differences of each
actual field were compared with an independent weak SH curl projection,
including its distributional footprint contribution. At the same nine
off-interface ribbon footpoints, the RMS of ``curl - projected curl`` is:

.. list-table:: Normal-trace truncation attribution, nT/s
   :header-rows: 1

   * - Magnetic contribution
     - Normal degree 72
     - Normal degree 128
   * - Inner normal field
     - 0.00000994
     - 0.00000277
   * - Outer normal field
     - below 3e-12
     - below 3e-12
   * - Volume-current toroidal field
     - 0.4261
     - 0.2608
   * - Volume-current poloidal field
     - 0.01302
     - 0.000000044
   * - Junction sheet
     - 0.01495
     - 0.01511
   * - Signed sum before taking RMS
     - 0.4268
     - 0.2646

The weak projected total curl is below ``8e-11 nT/s`` in both cases,
confirming the discrete equilibrium independently. The dominant
unresolved term in this experiment is therefore the **cap volume-current
cusp**, not the separate junction sheet. Adding only the logarithmic
normal trace associated with a sheet jump would miss it. These are fixed
reference-state diagnostics, not a new converged native history.

``check_mage_impedance`` now records
``initial_reference_normal_trace`` automatically for its linear native
reconstruction. It batches the inner-normal, outer-normal, volume-current
and junction states through the actual gap field evaluator and retains
their signed residuals alongside the unmasked total. It also reports
the physical and weak-projected radial Faraday residuals independently.
The diagnostic does not alter the evolution or subtract any error from it.
A smooth manufactured mode and a deliberately unresolved current field
check both outcomes; the latter clears under normal-degree refinement
while its directly evaluated magnetic field remains unchanged.

To isolate that approximation further, a conditional equilibrium study
holds the native current coordinates, junction field, auxiliary degree
128 and outer normal field fixed. Only the inner normal trace is varied.
With :math:`K=K_{\rm fixed}-\hat r\times\nabla_\Omega p`, its exact
potential-continuation relation is

.. math::

   p_n=\frac{2n+1}{\mu_0n(n+1)[1-(a/R)^{2n+1}]}q_n.

The study solves the full coupled sheet condition
:math:`\operatorname{curl}_S(\mathsf R_I K)=0`, including Hall coupling, not
independent modal relaxation. Fourier blocks separate because this
experiment's resistance is axisymmetric. This is **not** a re-solved gap
equilibrium or an evolved native history. At degree 128 it reproduces the
original inner normal coefficients to ``8.7e-11`` relative.

.. list-table:: Conditional inner-normal refinement, fixed current fields
   :header-rows: 1

   * - Normal degree
     - Nine-probe curl RMS, nT/s
     - Largest normalized footprint-band weak rate, nT/s
   * - 128
     - 0.26458
     - 0.0021036
   * - 192
     - 0.24296
     - 0.0005374
   * - 256
     - 0.12330
     - 0.00008075
   * - 384
     - 0.24105
     - 0.00002348
   * - 512
     - 0.10234
     - 0.000007415

The weak tests are fixed C2 latitude bumps in five-degree bands around
each footprint, multiplied by each retained Fourier phase. They are
diagnostic test functions, not smoothing applied to the model. Doubling
independent diagnostic quadrature from 512 to 1024 nodes per interval
changes any weak test by less than ``1e-8 nT/s``. The corresponding
pointwise curl remains oscillatory under normal-degree refinement.
From degree 384 to 512, whole-sphere Br and K change by 0.452% and 0.243%,
but the fixed footprint bands change by 3.17% and 3.93%. Bulk changes are
0.106% and 0.0571%. This supports a slowly converging spatial cusp, not
acceptance of a coarse pointwise solution. A dynamic singular-basis
enrichment still needs consistent field continuation, energy and volume
work; a static cancellation is not justified by this equilibrium study.

The reproducible CPU diagnostic is ``scripts/tools/check_normal_trace.py``.
Given the JSON/NPZ pair from a completed degree-128 native case:

.. code-block:: bash

   python -m scripts.tools.check_normal_trace native-normal128.json \
       --case resolution_1 --degrees 128 192 256 384 512 \
       --assembly-order 1056 --diagnostic-order 1024 \
       --output normal-trace-refinement.json

The selected case may belong to a survey that later failed at a finer
resolution. A manufactured nonzero electrostatic field independently
checks both Hall signs and hemispheric polarities, and a CLI test checks
that source-normal, source-current and target-normal spaces remain
distinct. No energy matrix, additional physical state or gap-density
assumption enters this conditional sheet solve.

An exact exterior response without an exterior volume solver
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a stationary exterior linearization, an appropriate target boundary
relation is a causal surface admittance, acting on tangential fields:

.. math::

   -\frac{\mathbf n\times\delta\mathbf b_t}{\mu_0}
       =\mathcal Y_{\rm ext}*\delta\mathbf E_t,\qquad
   \partial_t\delta b_n=-\operatorname{curl}_S\delta\mathbf E_t.

The star denotes temporal convolution; spatial coupling is also permitted.
The sign makes the exterior power
:math:`\delta\mathbf E_t\cdot\mathcal Y_{\rm ext}*\delta\mathbf E_t`.
A passive response may store and return energy: its instantaneous power
need not always be positive. In the Laplace domain its admittance must
be analytic and have a nonnegative Hermitian part for
:math:`\operatorname{Re}p>0`, using the physical surface-power pairing.
The homogeneous relation describes an initially unexcited correction
exterior; pre-existing exterior disturbances require their own boundary
source/history, not a silently zero incoming state.

The reference contributes an affine drive to the same boundary relation.
Its measured electric and normal magnetic fields must satisfy surface
Faraday on the same surface and in the same frame. The correction's normal
trace follows that law; it cannot independently be clamped while claiming
general transmission. Eliminating an exterior into this operator introduces
no exterior fluid variables, but can require boundary history. No generic
operator or new object is added before its physical kernel is determined.

A simple exact calculation already separates the two boundary sectors.
Consider a uniform cold ideal plasma in :math:`z>0`, with radial
:math:`\mathbf B_0=B_0\hat z`, constant :math:`v_A`, horizontal Fourier
wavenumber :math:`k>0`, and Laplace frequency :math:`p>0`. The decaying
solutions are proportional to :math:`\exp(ikx-\kappa z)`. Linear momentum,
ideality and Faraday give

.. math::

   \begin{array}{lll}
   \text{shear:}&\kappa_A=p/v_A,&Y_A=1/(\mu_0v_A),\\
   \text{fast:}&\kappa_F=\sqrt{k^2+p^2/v_A^2},&Y_F=\kappa_F/(\mu_0p).
   \end{array}

Here the shear electric field is along :math:`\hat x` and the fast electric
field along :math:`\hat y`. These are two eigenvalues of the surface
admittance, not two independently prescribed electric fields. For the fast
branch,

.. math::

   b_x=-\kappa_F E_y/p,\qquad b_n=-ikE_y/p.

At low frequency, :math:`p/(kv_A)\ll1`,
:math:`b_x/b_n\to-i`: the magnetic field approaches the decaying potential
continuation. It does not approach :math:`b_n=0`. At high frequency the
fast admittance approaches :math:`1/(\mu_0v_A)`, but in general it is not
a second constant Alfvén load. A SymPy test verifies both modes directly
against linear momentum, Faraday, ideality and magnetic divergence, plus
these limits. The uniform oblique extension below is also implemented;
neither calculation validates a curved dipole kernel.

For a curved exterior, its FAC continuation and potential contribution
must be treated together. Simply attaching a vacuum exterior to a region
through which FAC exits would omit the current's exterior field. Therefore
the radial low-frequency result motivates the next boundary calculation
but is not silently installed as a general dipole boundary. In particular,
with :math:`g=-\mathbf n\times\mathbf b_t/\mu_0`, surface Ampere gives
:math:`\operatorname{div}_S g=j_n`. A vacuum tangential magnetic trace is
a surface gradient and therefore has :math:`j_n=0`. It cannot accept
independent crossing FAC without an exterior current or a surface sheet.

Implemented uniform oblique half-space response
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``cold_plasma_half_space_admittance`` returns an ordinary ``LinearMap``
from the two tangential electric components to :math:`g`. It eliminates
the uniform exterior analytically, including both shear and fast waves.
It is a **Fourier/Laplace-domain building block and benchmark**, not yet
connected to ``DipoleGap`` or MAGE time integration. There is no new
exterior simulation object, spatial mesh or time-domain approximation.
The model linearizes about a stationary, uniform, cold ideal plasma
in :math:`z>0`, with zero initial perturbation, real tangential :math:`k`, and
:math:`\operatorname{Re}p>0`. Optional Boris inertia changes the same
transverse inertia in momentum and wave speed, not only the impedance.

For example, the following uses one horizontal wavenumber and one Laplace
frequency. ``E_t`` contains transformed amplitudes, **not instantaneous
time samples**:

.. code-block:: python

   from kompe.constants import MU0
   from kompe.math import get_array_module
   from pynamit.simulation.electrodynamics.alfven import (
       cold_plasma_half_space_admittance,
   )

   xp = get_array_module()
   B_ref = xp.asarray([2e-5, 0.0, 3e-5])  # T, Cartesian x/y/z
   k = xp.asarray([1e-6, 2e-6])          # rad/m
   p = 0.2 + 0.5j                       # 1/s, Re(p) > 0
   Y = cold_plasma_half_space_admittance(B_ref, 2e-18, k, p)
   E_t = xp.asarray([1e-3, 2e-3j])
   g = Y(E_t)
   b_t = MU0 * xp.stack((-g[1], g[0]))
   b_n = -1j * (k[0] * E_t[1] - k[1] * E_t[0]) / p

Setting ``p`` to a timestep inverse is not a time integrator. A causal
time-domain use must retain the kernel's history, and the normal magnetic
trace must satisfy surface Faraday with the same initial condition.

Define :math:`h=\mathbf B_0/|\mathbf B_0|`, :math:`t=h_t`,
:math:`c=h_z\ne0`, :math:`C=|c|`, :math:`s=\operatorname{sign}c`,
:math:`r=p/v_A`, and :math:`Jk=(-k_y,k_x)`. The decaying roots are

.. math::

   q_A=\frac rC+\frac{i k\cdot t}{c},\qquad
   q_F=q=\sqrt{|k|^2+r^2},\qquad \operatorname{Re}q>0.

For a mode with normal decay :math:`\exp(-q_{\rm mode}z)`, ideality and
Faraday give

.. math::

   E_n=-t^T E_t/c,\qquad
   g=\frac{q_{\rm mode}I-i k t^T/c}{\mu_0p}E_t,\qquad
   p b_n=-i(Jk)^T E_t.

The shear/fast tangential electric columns may be chosen as
:math:`a=ik+sr t` and :math:`f=J(qt+ic k)`. Eliminating their amplitudes
and canceling the common :math:`q_A-q_F` factor gives the regular result

.. math::

   Y(p,k)=\frac{
     (Jk)(Jk)^T+r(r+Cq)I+(rq/C)tt^T
          +isr(tk^T-kt^T)
   }{\mu_0p(q+Cr)}.

The denominator :math:`q+Cr` has positive real part. This expression
needs no wavenumber normalization, eigenvector inverse or root-separation
cutoff. It also avoids subtracting the leading fast contribution to
obtain the much smaller quasistatic shear response.

Coincident roots can have only one eigenvector, so checking two plane
waves alone is insufficient. The full propagation matrix
:math:`Q=\mu_0pY+i k t^T/c` determines
:math:`E_t(z)=\exp(-Qz)E_t(0)`. For
:math:`t=(0.8,0)`, :math:`c=\pm0.6`, :math:`k=(0,k_0)`, and
:math:`p/v_A=0.75k_0`, it has the form
:math:`Q=1.25k_0I+N`, :math:`N^2=0` with :math:`N\ne0`.
The tests include this generalized mode and independently check momentum,
all components of Faraday, ideality and magnetic divergence using the
propagation matrix, including complex frequencies and both field polarities.

The complex Poynting identity gives

.. math::

   \operatorname{Re}(E_t^\dagger Y E_t)
    =\operatorname{Re}p\int_0^\infty
       \left(\rho_{\rm eff}|v|^2+|b|^2/\mu_0\right)\,dz>0.

Thus the eliminated exterior is passive, including its stored energy.
Independent energy tests integrate the decaying response through a
continuous Lyapunov equation; they do not infer passivity merely from
the signs of the coefficient array. For positive real :math:`p`,
:math:`Y` is Hermitian. At :math:`k=0`,

.. math::

   Y=\frac{I+tt^T/[C(1+C)]}{\mu_0v_A}.

For fixed :math:`k\ne0` and positive :math:`p\to0`, with
:math:`u=k/|k|` and :math:`w=t-isCu`,

.. math::

   Y=\frac{|k|}{\mu_0p}(I-uu^T)
       +\frac{ww^\dagger}{\mu_0v_A C}+O(p).

The first term gives the potential magnetic continuation in the fast
sector; the finite current-carrying shear response remains. These limits
do not commute with :math:`k\to0`. Exactly tangent fields are rejected:
ideality then constrains :math:`E_t` instead of determining :math:`E_n`.
Clipping :math:`C` would change that boundary problem.

The wave sectors follow the usual `cold-plasma MHD dispersion relations
<https://farside.ph.utexas.edu/teaching/plasma/lectures/node73.html>`_.
The surface formula and the tests above are an independent elimination
of those equations, not a claim that a locally uniform kernel is an
exact boundary for a spatially varying dipole.

A changing normal trace also changes the scalar current coupling. Writing
the boundary field as :math:`E_t=-G\phi+L\dot z`, with :math:`z` the
normal magnetic coefficients and :math:`W` the surface-area metric,

.. math::

   J=-G^*Wg=G^*W Y G\phi-G^*W Y L\dot z

in the frequency domain, in addition to reference/history forcing.
The existing Faraday lifting :math:`L` is area-orthogonal to homogeneous
gradients, not generally admittance-orthogonal. Reusing only
:math:`J=Y_A\phi` would omit the second term. Likewise, changing the
outer magnetic continuation requires recomputing the gap/exterior energy
and their cross terms, not simply removing a fixed-normal flag.

.. _slow-boundary-response:

Smallest storage-retaining nonreturning response
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The constant full terminating impedance is the exact normal-incidence
limit, not the old scalar FAC load:

.. math::

   Z_\infty=\mu_0v_A\left(I-\frac{tt^T}{1+C}\right),\qquad
   Y_\infty=Z_\infty^{-1}
       =\frac{I+tt^T/[C(1+C)]}{\mu_0v_A}.

It is passive but misses the low-frequency magnetic storage term. With
:math:`K=|k|>0`, :math:`u=k/K`, :math:`v=Ju`, and
:math:`w=t-icu`, retain the first two terms of the exact response instead:

.. math::

   g &= \frac{i v}{\mu_0}b_n+D E_t,\qquad
   D=\frac{ww^\dagger}{\mu_0v_A C},\\
   \dot b_n&=-iK v^T E_t.

``quasistatic_half_space_response_operators`` returns the two maps in the
first equation. There is no frequency or timestep parameter, automatic
method selection, fitted relaxation variable or new boundary class.
Surface Faraday supplies the second equation. The stored magnetic trace
must agree with the gap reconstruction, including at the initial time;
it is not automatically a new independent degree of freedom. The rank-one
matrix :math:`D` is not invertible: a complete magnetic reconstruction may
impose algebraic constraints instead. Do not use a pseudoinverse to
silently discard these constraints.

For each Parseval-normalized horizontal Fourier mode, boundary power obeys

.. math::

   \operatorname{Re}(E_t^\dagger g)
     =\frac{d}{dt}\frac{|b_n|^2}{2\mu_0K}
       +\frac{|w^\dagger E_t|^2}{\mu_0v_A C}.

The first term is magnetic storage; the second is nonnegative radiation.
The storage magnetic trace is exactly
:math:`b_t=-i u b_n`, the decaying potential continuation. This does not
make the whole exterior current-free: the electric-response term carries
the current sector and its oblique cross-coupling. For a gradient electric
field its FAC projection recovers the existing scalar conductance, but
its rotational magnetic response and the reverse coupling are also kept.
The numerical tests independently verify these statements, bulk curl/div
for the stored potential field, and the integrated magnetic energy.

The approximation requires :math:`\epsilon=p/(v_AK)` small. Its first
omitted dimensionless term is

.. math::

   \mu_0v_A(Y-Y_{\rm slow})
      =\epsilon\left(I-ww^\dagger-\tfrac12vv^T\right)
           +O(\epsilon^2).

Although the full-matrix relative error can be :math:`O(|\epsilon|^2)`,
the gradient sector generally has an :math:`O(|\epsilon|)` error.
Accuracy also becomes nonuniform near grazing. Neither the timestep nor
a norm dominated by the large magnetic-storage term establishes validity.
The zero-wavenumber mode uses the distinct exact response above; this
factory rejects it rather than silently changing approximations.

Simply adding the next derivative term is not a safe global improvement:
the determinant of its coefficient is
:math:`-(t\cdot v)^2/2`, so it is generally indefinite and cannot be
interpreted as positive electric storage. No such term is added.

Reproducible boundary-accuracy audit
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Run the CPU diagnostic without native input files:

.. code-block:: bash

   python -m scripts.tools.check_boundary_response --output /tmp/boundary.json

It compares the constant full impedance and the slow response against the
exact kernel, for real and weakly damped complex frequencies, both field
polarities, multiple obliquities and wavevector directions. It reports
gradient/rotational action errors separately, plus

.. math::

   \left\|(Y_{\rm approx}-Y)Y^{-1}\right\|_2
    =\max_{E_t\ne0}
       \frac{\|(Y_{\rm approx}-Y)E_t\|}{\|YE_t\|}.

This last measure includes arbitrary complex mixtures of the two
electric polarizations. The inverse notation defines the measure; the
code uses independent 2-by-2 solves with no cutoff. It never materializes
a matrix coupling independent Fourier samples.

The default dimensional comparison uses the inspected ``Gamera_Dong``
archive's radius 9567.15 km, dipole moment
:math:`-7.6845851\times10^{15}` T m³, Boris limit 1000 km/s, and first-cell
solid-angle-weighted mean density :math:`6.1103702\times10^{-18}` kg/m³.
That density is an explicit uniform benchmark, not measured face density
or a gap inertia profile. At magnetic latitude 30 degrees it gives
:math:`v_A=972.67` km/s. The CLI exposes these physical parameters.
The conversion :math:`K=\sqrt{\ell(\ell+1)}/R_M` only supplies a spatial
scale; it does not turn the planar kernel into a spherical solution.
Oscillation periods use :math:`\operatorname{Im}p=2\pi/T`, while real
Laplace time scales use :math:`p=1/T`; these are reported separately.

For the default obliquity, the worst slow-response error across the three
sampled wavevector directions is:

.. list-table:: Relative boundary-traction error (percent)
   :header-rows: 1

   * - Degree-scale
     - 20 s period
     - 60 s period
     - 300 s period
   * - 6
     - 60.8
     - 14.4
     - 2.76
   * - 30
     - 8.94
     - 2.93
     - 0.585
   * - 94
     - 2.84
     - 0.944
     - 0.189

These are boundary-response errors, not predicted errors in ionospheric
currents. The constant full load approaches 100% error in the slow,
storage-dominated radial fast sector. Near grazing it can be substantially
worse for mixed polarizations. Low-degree modes additionally violate the
local-planarity premise; agreement at small frequency would not resolve
that geometric limitation. The approximately 10 s native output cadence
does not prove that faster physical response modes are absent.

These differences do **not** invalidate a deliberately chosen local
impedance. They measure its departure from this particular exterior
plasma model, not an error against the definition of the terminating
model. The full local load is implemented above; it is not automatically
the MAGE default. The slow maps remain alternative, explicitly limited
building blocks. Reproducing the exact half-space instead would require
the kernel's temporal dependence; reproducing a curved exterior would
also require an independently justified spatial construction.

.. _loaded-gap-boundary-audit:

Boundary sensitivity after closing the ionospheric gap
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

An isolated admittance error does not directly measure the error in an
ionospheric current. ``force_free_gap_response`` in
``scripts/tools/check_boundary_response.py`` therefore closes an independent
planar boundary problem. The gap has uniform, fixed, nongrazing B0 and
retains ideality, force-free current, magnetic divergence and all components
of Faraday. The lower half-space is potential. At the ionospheric sheet,
``E_t=R*K+f``; at the upper surface, ``g=Y*E_t`` with
``g=-zhat cross b/mu0``. Both normal fields respond through Faraday. The
prescribed sheet drive f and the whole gap are identical for each upper
boundary comparison. The upper correction has no incoming drive.

For horizontal Fourier wavenumber k, positive-real-part Laplace frequency
p and zero initial perturbation, define

.. math::

   K=|k|,\quad u=k/K,\quad v=(-u_y,u_x),\quad
   \widehat B_0=(t,c),\quad
   \zeta=Kz,\quad \widetilde g=\mu_0p g/K.

Tangential Faraday and the field-aligned Ampere law give

.. math::

   \partial_\zeta E_t=-i u(t^T E_t)/c-\widetilde g,\qquad
   \partial_\zeta\widetilde g=-v(v^T E_t)-i t(u^T\widetilde g)/c.

The remaining traces are

.. math::

   E_z=-t^T E_t/c,\qquad
   b_z=-iK v^T E_t/p,\qquad
   b_t=(K/p)J\widetilde g,

where J rotates a tangential vector by +90 degrees. At the sheet,
the decaying lower potential field gives
:math:`g_-=-K vv^T E_t/(\mu_0p)`, hence
:math:`\mathbf K=g_- - g_+`. These equations supply a four-by-four
boundary solve after an analytic spatial matrix exponential. The four
entries are field traces, not extra evolving states. There is no vertical
finite-difference mesh or frequency-dependent adjustment to the gap
equations. This is a Fourier/Laplace calculation, not an implemented
time-domain convolution or a substitute of ``p=1/dt``.

The regression ``test_loaded_gap.py`` checks independently written
Cartesian curls, divergence, both electric boundary laws, current mapping
``alpha(z)=alpha(0)*exp(-i*k.t*z/c)`` and the same mapping for p*alpha.
Both magnetic polarities, real and complex frequencies, all three exterior
choices and mixed electric polarizations are exercised. Volume quadrature
also checks

.. math::

   2\operatorname{Re}p\,(U_{\rm gap}+U_{\rm below})
   =-\operatorname{Re}(\mathbf K^\dagger f)
    -\operatorname{Re}(\mathbf K^\dagger R\mathbf K)
    -\operatorname{Re}(E_t(d)^\dagger g(d)).

Here energy is per horizontal area with the complex-mode convention
:math:`U=\int|b|^2/(2\mu_0)\,dz`. This is magnetic storage in the
inertia-free gap and below the sheet; the upper term accounts for the
chosen exterior response. The exact exterior has inertia, but the gap
does not: even this benchmark's reference is **not** full MHD throughout.
Separate radial Hall-free tests solve the affine shear and hyperbolic
magnetic-storage sectors directly; they check both the response and the
reported error measure. The zero-gap limit recovers direct sheet matching.

Reproduce the finite sweep with:

.. code-block:: bash

   python -m scripts.tools.check_boundary_response --coupled-gap \
       --output /tmp/loaded-gap.json

It saves 108 parameter cases, each at four frequencies: normal direction
cosines 1, 0.6 and 0.2, both polarities, three wavevector directions,
``K*d`` of 0.25, 1 and 3, and real and weakly damped oscillatory Laplace
directions. Pedersen and Hall resistances normalized by ``mu0*v_A`` are
0.2 and 0.12. No native data or gap density are required. Condition numbers
and boundary residuals accompany each solve; the 2026-10-01 run had maxima
approximately 7.1e4 and 5.2e-14, respectively. These are algebraic checks,
not estimates of physical model error.

For the illustrative case ``Bhat=(0.8,0,0.6)``, k along y, ``K*d=1``
and real positive p, the worst relative response errors over arbitrary
complex mixtures of the two sheet-drive polarizations are:

.. list-table:: Errors relative to the same gap with the exact uniform exterior
   :header-rows: 1

   * - ``p/(v_A*K)``
     - Constant: E (%)
     - Storage-retaining: E (%)
     - Constant: sheet current (%)
     - Storage-retaining: sheet current (%)
   * - 0.001
     - 19.61
     - 0.01714
     - 73.73
     - 0.1292
   * - 0.01
     - 18.00
     - 0.1663
     - 70.59
     - 1.248
   * - 0.1
     - 9.561
     - 1.311
     - 53.99
     - 10.10

The metric is :math:`\|(T_{\rm approx}-T)T^{-1}\|_2` for the
two-by-two sheet response T; each observable has its own maximizing
drive. It is not the fractional change under every forcing or the
difference between two native time histories. The report also retains
separate gradient/rotational drives and the exact response norms.

Gap coupling matters: for a radial field, ``K*d=1`` and the same 0.01
frequency ratio, the constant model's worst E error is 14.29%, while its
sheet-current error is only 0.3064%. Conversely, oblique coupling can
transmit a large current error. Large isolated traction errors cannot
simply be relabeled as ionospheric errors, or dismissed as irrelevant.

This finite benchmark supports investigating exterior magnetic storage
before claiming realistic accuracy for the constant load. It does not
justify installing the planar slow kernel pointwise on a dipole sphere.
A curved replacement must handle the continued FAC's magnetic field,
global potential continuation, their coupling and energy, grazing traces
and the declared treatment of exterior connectivity together. The existing
curved absorber and its validation contract are unchanged by this audit.

.. _spherical-exterior-storage:

Spherical storage without an extra evolving state
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The boundary can include exterior magnetic storage without introducing
an exterior grid or fluid state. A radial spherical benchmark establishes
this directly, rather than replacing a planar wavenumber by a spherical
one. It also makes the necessary exterior assumption explicit:

.. math::

   B_0(r)=B_R(R/r)^2\,\widehat r,\qquad
   \rho(r)=\rho_R(R/r)^4,\qquad
   v_A=|B_R|/\sqrt{\mu_0\rho_R}=\text{constant}.

The exterior is stationary, cold, linear and ideal, initially unexcited,
with no incoming wave from infinity. Either magnetic polarity gives the
same response. The speed profile is **chosen**, not inferred from a
measurement at R. This radial shell benchmark is not a dipole exterior
or an assumption about the actual MAGE density profile.

For one spherical harmonic of degree :math:`\ell\geq1`, put
:math:`N=\ell(\ell+1)` and use the electric coefficients

.. math::

   E_t=e(r)\nabla_\Omega Y_{\ell m}
       +w(r)\widehat r\times\nabla_\Omega Y_{\ell m},\qquad E_r=0.

At Laplace frequency :math:`\operatorname{Re}p>0`, ideality and momentum
give :math:`j_t=pE_t/(\mu_0v_A^2)`. Substituting Faraday and Ampere yields
separate shear and fast equations:

.. math::

   (re)''-(p/v_A)^2(re)&=0,\\
   (rw)''-\left[N/r^2+(p/v_A)^2\right](rw)&=0.

Their decaying solutions are

.. math::

   e(r)=\frac Rr e(R)e^{-p(r-R)/v_A},\qquad
   w(r)=w(R)\frac{k_\ell(pr/v_A)}{k_\ell(pR/v_A)},

where :math:`k_\ell` is a modified spherical Bessel function. Faraday
then gives all magnetic components:

.. math::

   b_r=\frac{Nw}{pr}Y_{\ell m},\quad
   b_{\rm cf}=\frac{(rw)'}{pr}\nabla_\Omega Y_{\ell m},\quad
   b_{\rm df}=-\frac{(re)'}{pr}\widehat r\times\nabla_\Omega Y_{\ell m}.

With :math:`g=-\widehat r\times b/\mu_0` and :math:`x=pR/v_A`,
the exact exterior response in this coefficient order is diagonal:

.. math::

   g_{\rm cf}&=\frac{e(R)}{\mu_0v_A},\\
   g_{\rm df}&=\frac1{\mu_0v_A}
       \left[\frac{\ell}{x}+\frac{k_{\ell-1}(x)}{k_\ell(x)}\right]w(R).

``radial_cold_plasma_admittance`` evaluates the Bessel ratio by its
degree recurrence and returns a diagonal ``LinearMap``. It preserves
NumPy/JAX field application, broadcasting, complex adjoints and batches;
there is no materialized spherical boundary matrix. This is an exact
frequency-domain benchmark: its full fast response has temporal memory,
and ``p=1/dt`` is not a valid time-domain replacement.

``test_radial_exterior.py`` compares the recurrence to independent Bessel
derivatives, differentiates the exterior fields to check momentum,
ideality, magnetic divergence and every Faraday component, and integrates
both magnetic and kinetic energy to infinity. With complex-mode energy
:math:`U=\int(|b|^2/\mu_0+\rho|v|^2)/2\,dV`, the checked identity is

.. math::

   R^2 N\|Y_{\ell m}\|^2
       \operatorname{Re}\{e(R)^*g_{\rm cf}+w(R)^*g_{\rm df}\}
   =2\operatorname{Re}p\,U.

The slow limit retains magnetic storage:

.. math::

   Y_{\rm fast}=\frac{\ell}{\mu_0pR}+O(p),\qquad
   g_{\rm df}=\frac{b_n}{\mu_0(\ell+1)},\qquad
   \dot b_n=\frac NR w(R).

Here :math:`b_n` is the coefficient of the normal magnetic trace, not an
additional relaxation variable. In this limit the fast field is the
decaying exterior potential field with

.. math::

   U_{\rm ext}=\frac{R^3\|Y_{\ell m}\|^2}{2\mu_0(\ell+1)}b_n^2.

For real fields, its boundary work is exactly :math:`\dot U_{\rm ext}`.
The spherical leading coefficient is :math:`\ell/R`, **not**
:math:`\sqrt{\ell(\ell+1)}/R`; the latter planar substitution is about
41 percent too large at degree one. Slow time dependence alone does not
remove low-degree curvature effects.

Connection to the existing radial evolution
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Let the inner sphere be a, the upper sphere R, and
:math:`b_r(a)=qY_{\ell m}`. In the force-free radial gap the potential
part has regular and decaying solid-harmonic branches. Matching its
tangential magnetic trace to the slow exterior removes the regular branch:

.. math::

   b_r(R)=(a/R)^{\ell+2}qY_{\ell m}.

The outer normal field is **responding, not clamped to zero**. It is
determined by q. Together with the FAC-associated field
:math:`b_F=(a/r)T\,\widehat r\times\nabla_\Omega Y_{\ell m}`, only the
two existing radial coordinates :math:`(q,T)` remain. Add the exterior
potential energy to the gap and lower potential energy. The total stored
magnetic energy is

.. math::

   U=\frac{\|Y_{\ell m}\|^2}{2\mu_0}
       \left[a^3C_\ell q^2+a^2(R-a)NT^2\right],\qquad
   C_\ell=\frac{2\ell+1}{N}.

The shear sector is terminated by its outgoing load; its exterior is not
part of this stored energy. For constant sheet resistances, outward
background field, no wind and incoming voltage coefficient chi, the
resulting gap equations are

.. math::

   \dot q&=-\frac{NC_\ell\eta_P}{\mu_0a}q
            +\frac{N\eta_H}{\mu_0a}T,\\
   (R-a)\dot T&=-\frac{C_\ell\eta_H}{\mu_0}q
                -\left(v_A+\frac{\eta_P}{\mu_0}\right)T+\frac\chi a.

These are the existing unshielded ``radial_alfven_evolution_operators``,
not a new state model. ``test_boundary_replay.py`` recovers them by
reducing the three-trace gap assembly and adding the independently
calculated exterior energy. It also checks the reconstructed endpoint
electric field and, with zero incoming drive,

.. math::

   P_{\rm upper}
       =\dot U_{\rm ext}
        +\frac{a^2N\|Y_{\ell m}\|^2v_A}{\mu_0}T^2.

Omitting exterior storage changes the radial-field evolution even with
unchanged boundary constraints and loads. A separate comparison of the
weak and modal operators covers spatially varying Hall/Pedersen
conductances. No extra state, fit, pseudoinverse or temporal filter is
needed for this slow radial reduction.

This is useful evidence for a simple storage-retaining boundary, not a
completed curved replacement. For a dipole/IGRF, continued FAC can itself
produce poloidal magnetic field and couple to potential continuation.
That combined trace and energy operator, its grazing behavior and its
choice of exterior connectivity still require derivation. Nor may the
radial relation above be imposed on arbitrary prescribed MAGE data:
a reference-plus-correction construction must retain its affine forcing
and Faraday compatibility. None of these radial tests establishes those
curved claims or removes the gap's inertia-free timescale restriction.

What temporal memory actually remains
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The exact uniform response does not need an exterior fluid model. Define

.. math::

   H(\epsilon)&=\frac1{\sqrt{1+\epsilon^2}+C\epsilon},\\
   A&=CI+tt^T/C,\quad P=(Jt)(Jt)^T,\quad V=vv^T,\quad
   R=tu^T-ut^T.

Then the same exact admittance can be written

.. math::

   \mu_0v_A Y=A+H(\epsilon)
       \left(\epsilon P+V/\epsilon+i\operatorname{sign}(c)R\right).

One scalar causal kernel is shared by both tangential components. Faraday
replaces :math:`(V/\epsilon)E_t` by :math:`i v_A v b_n`, so the integral
part is tied to the physical normal trace. The square-root branch points
preclude an exact finite-dimensional, constant-coefficient ODE
realization for general nonzero wavenumber. Keeping convolution history
is a numerical representation of this response, not additional fluid
physics or an arbitrary fitted state. A causal time-domain discretization
of that full kernel is not supplied by the slow two-map factory.

Connectivity and acceptance criteria
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For the selected nonreturning model, independent termination deliberately
omits transmission through the excluded exterior. It is not a statement
that the actual field lines are open. If that exterior were instead
modeled as connected, neighboring ports would have to approach conjugate
transmission as their excluded connector becomes short. The current
independent loads do not have that limit. They define a separate **weak
absorbing-interface experiment**, with the resulting separating current
sheet retained explicitly. Its general Hall-coupled convergence is not
established by the exact Hall-free example.

An exact uniform shear connector illustrates the distinction without
requiring a volume implementation. For length :math:`L`, speed :math:`v_A`,
and zero initial exterior perturbation, eliminate
:math:`E''=(p/v_A)^2E`. With both electric endpoint components expressed in
the same transverse direction and port normals pointing into the connector,
the two-port admittance is

.. math::

   \begin{pmatrix}g_0\\g_L\end{pmatrix}
   =\frac1{\mu_0v_A}
   \begin{pmatrix}\coth h&-\operatorname{csch}h\\
                  -\operatorname{csch}h&\coth h\end{pmatrix}
   \begin{pmatrix}E_0\\E_L\end{pmatrix},\qquad h=pL/v_A.

The equal/opposite endpoint eigenvalues are
:math:`\tanh(h/2)/(\mu_0v_A)` and :math:`\coth(h/2)/(\mu_0v_A)`.
For real :math:`p>0` both are positive. As :math:`L\to0`, the equal-field
eigenvalue vanishes while the difference-field eigenvalue diverges as
:math:`2/(\mu_0pL)`: bounded magnetic traces require matching endpoint
electric fields. Independent Alfvén loads instead arise for
:math:`pL/v_A\gg1` with real positive :math:`p`, the semi-infinite/early-time
limit, not for a short connector. A finite lossless connector does not
become absorbing merely by increasing a real oscillation frequency.
The same solution obeys
:math:`E_L-E_0=-p\int_0^L b\,ds`, the straight-field ribbon equation.
These statements have an independent symbolic test.

For a curved flux tube the appropriate geometric covectors, area factors,
speed profile and magnetic coupling must replace the uniform formula.
The example establishes that a boundary operator can retain transmission
and memory without an exterior fluid grid; it is not installed as a
dipole/MAGE approximation with invented connector parameters.

The dynamic-normal mode implements a local full-impedance superposition
contract. The old prescribed-normal experiment does not. Before enabling
the new mode as a general curved ``Simulation`` workflow, require:

* Explicit choice of the boundary model. The local full impedance needs
  no history; an exact eliminated exterior generally does. Surface
  Faraday and the chosen grazing trace must remain compatible.
* Convergence for the selected independent terminating loads and their
  weak current sheet. A conjugate-port limit is required only if the
  exterior model is changed to include that transmission.
* Independent local/weak Faraday, current-alignment, integrated-interface
  current and observable convergence, not just discrete passivity.

Negligible gap inertia remains an explicit approximation, not a demand for
an extra plasma profile or state in this workflow. A quantitative travel-time
check would test that approximation for a particular application; it is not
a missing boundary equation. No taper, extra damping, or inferred gap
density supplies the numerical convergence checks above. The mapping and
preassembled magnetic operators remain useful; their numerical success must
not choose the exterior physics.

Relation to DynaMIT and the physical assumptions
------------------------------------------------

The magnetic-state viewpoint is the same as in
`Laundal et al. (2025) <https://angeo.copernicus.org/articles/43/803/2025/>`_:
currents follow from Ampere's law, the sheet law gives E, and Faraday's law
advances the magnetic field. Retaining the changing ribbon flux in that
paper's equation (27), instead of making the approximation leading to
equation (29), extends its treatment of the gap; it is not an electrostatic
replacement. A boundary voltage is a trace variable, not an assumption
that the electric field throughout the gap has zero curl.

The centered-dipole extension assumes

.. math::

   \mathbf B=\mathbf B_0+\mathbf b,\quad |\mathbf b|\ll|\mathbf B_0|,
   \qquad \partial_t\mathbf B_0=0,

   \nabla\cdot\mathbf b=0,\qquad
   \nabla\times\mathbf b=\mu_0\alpha\mathbf B_0,\qquad
   \mathbf B_0\cdot\nabla\alpha=0,

   \mathbf E\cdot\mathbf B_0=0,\qquad
   \dot{\mathbf b}=-\nabla\times\mathbf E.

Alpha is constant **along each connected background field-line segment**,
not constant in time. Pressure, gap inertia and parallel electric fields
are omitted; the field-line geometry does not move with the perturbation.
Below the sheet the perturbation is potential, without ground induction.
The ionosphere is a thin sheet with prescribed conductances and wind
forcing, using the background direction in its perpendicular resistance
tensor. This does not resolve height-dependent parallel closure or the
equatorial electrojet.

The outer normal magnetic trace and the incoming shear drive are separate
boundary data in the implemented prescribed-normal experiment. Its correction
has fixed outer normal field; its scalar
outgoing load is a stationary, local shear approximation, not a complete
MHD or compressional boundary condition. A prescribed MAGE reference is
not changed by the correction, but its boundary data must still be
compatible with the reduced equations. Missing input is not a zero field.

These assumptions define the physical model. SH truncation, radial cells,
current patches and quadrature are separate numerical approximations.
Neither a passive energy balance nor a resolved time integrator verifies
all the physical assumptions. In particular, the local radiation choice
has a junction limitation demonstrated below in
:ref:`gap-junction-counterexample`.

Radial equations and inputs
---------------------------

Let :math:`a=R_I`, :math:`d=R_M-R_I` and
:math:`\mathbf E_I=-\nabla_\Omega\Phi_I+
\widehat{\mathbf r}\times\nabla_\Omega W_I`, where PynaMIT's electric
potentials are in V/m. The retained ribbon induction and sheet Faraday law are

.. math::

   \dot q=-a\Delta_S W_I,\qquad
   d\dot T=\chi/a-\Phi_I-v_A T.

The sheet law supplies :math:`\Phi_I,W_I` from the *current* values of both
magnetic states and the prepared conductance and wind. FAC is not eliminated
by the old instantaneous least-squares constraint. The fixed geometric rates
are ordinary ``LinearMap`` objects, compiled once per conductance response.

The incoming characteristic is a voltage, not just a prescribed electric
potential:

.. math::

   \chi=R_M\Phi_M+a v_A T.

At a field-normal boundary its electric-field form is
:math:`C_{\rm in}=\mathbf E_t+v_A\mathbf n\times\mathbf b_t`, with
:math:`\mathbf n` pointing from the gap into the excluded magnetosphere.
The ratio :math:`E/B` is :math:`v_A`; the impedance is :math:`\mu_0v_A`.
This load is applied to the shear/FAC sector. The potential magnetic sector
retains its separate exterior continuation: decaying continuation, or image
shielding with fixed outer normal field. A changing *prescribed* outer Br is
not supported: its compatible Faraday forcing must be included before that
restriction can be removed.

The outgoing-wave approximation omits returning waves. It is a physical
boundary assumption, not a solver option or a claim to reproduce all MAGE
response. Alfvénic boundary loads and their reflection limits are discussed
by `Lysak (2004) <https://doi.org/10.1029/2004JA010454>`_. The equations above
are the particular reduced radial model implemented here.

A complete researcher workflow
------------------------------

.. code-block:: python

   import numpy as np
   from pynamit import Simulation

   simulation = Simulation(
       Nmax=4, Mmax=4, Ncs=8,
       RI=6.5e6, RM=1.0e7,
       main_field_kind="radial",
       alfven_speed=8e5,            # fixed boundary speed, m/s
       magnetic_boundary_shielding=True,
       integrator="exponential",
       save_equilibria=False,
   )
   grid = simulation.model_grid
   simulation.inputs.set_conductance(
       pedersen=np.full(grid.size, 5.0),
       hall=np.full(grid.size, 3.0), grid=grid,
   )
   simulation.inputs.set_incoming_alfven_voltage(
       1e4 * np.cos(np.deg2rad(grid.theta)), grid=grid, time=0.3,
   )
   simulation.evolve_to_time(
       2.0, output_interval=0.1, initialize_from_equilibrium=False,
   )
   fields = simulation.output_coefficients()
   simulation.save("radial-response")
   reopened = Simulation.from_directory("radial-response")
   reopened.evolve_to_time(3.0)

Omitted initial state with ``initialize_from_equilibrium=False`` starts both
magnetic fields at zero. To supply a nonzero initial condition, pass both
explicitly to ``set_state(Br, toroidal_magnetic_potential=T)``. By default an
uninitialized simulation starts at the coupled equilibrium instead.
``equilibrium_coefficients`` solves the complete square Br/T system; it does
not use a pseudoinverse or truncate singular values in that system. As in
the ordinary model, spatial evaluation/projection still uses the configured
bases and projection policy. Finite spatial resolution remains an
approximation.

For spatially varying conductance, an adequately resolved quadrature grid
with ``area_weighted_least_squares=True`` retains the surface-integral
meaning of the projection. The tests check the full discrete energy
balance on a Gauss--Legendre grid: Hall terms do no net work, and the
magnetic-energy decrease equals Pedersen dissipation plus outgoing
Alfvén flux. This supplements the analytic uniform-sheet mode tests;
it does not remove the need for spatial convergence checks.

Unset incoming voltage means zero incident shear before its first record.
Inputs are held on their physical intervals. Voltage or conductance changes
do not jump either magnetic state; the new input acts from its timestamp
onward, including when that timestamp lies between requested output samples.
The existing Euler, exponential and adaptive integrators advance both states.
Adaptive absolute tolerance is in tesla for both, independent of output
spacing. Streamed and saved checkpoints retain both states, and old
algebraic-FAC checkpoints are not silently promoted to dynamic-FAC states.

One-way reference subtraction
-----------------------------

In the shear-wave model, hold the prescribed reference's incoming
characteristic fixed and let the correction radiate outward. A general
one-way boundary uses the affine exterior response specified in
:ref:`gap-boundary-contract`. Do not impose its E and b independently,
or add its existing outgoing response as another input.
If the total reduced equations are :math:`\dot x=A x+f`, the correction obeys

.. math::

   \delta\dot x=A\delta x+A x_M+f-\dot x_M.

The reference residual is essential unless the reference satisfies precisely
the same reduced equations. An unchanged reference coupled to a changed
ionospheric load generally has a nonzero residual. Homogeneous incoming
*correction* therefore does not mean zero physical drive. The current radial
``Simulation`` evolves the total reduced solution; it does not automatically
subtract or superpose a MAGE reference trajectory.

The intended high-latitude radiation condition allows a nonzero correction
while leaving MAGE's reference prescribed:

.. math::

   \mathbf E=\mathbf E_M+\delta\mathbf E,\qquad
   \mathbf B=\mathbf B_M+\delta\mathbf B.

For gap-crossing lines, an outgoing correction may carry nonzero fields,
current, and energy through the upper boundary. It is assumed not to return
from the excluded magnetosphere. In the field-normal shear limit,
:math:`\delta\mathbf E_t=-v_A\mathbf n\times\delta\mathbf B_t`.
In that represented shear sector, the Alfvén impedance is radiation
loading. The implemented oblique ``DipoleGap`` scalar law does not impose
the full outgoing vector condition; it also constrains the correction's
normal magnetic field. Those are separate assumptions. Lines closing
inside the gap still use both ionospheric loads and retain their
interhemispheric inductance.

``alfven_reference_operators`` compiles the reference's scalar incoming
drive using the same voltage space, current moments, and admittance as
the correction model:

.. math::

   \chi_M=\phi_M-Y_A^{-1}J_M,\qquad
   \delta J=Y_A\delta\phi.

Adding a represented outgoing shear wave changes :math:`\phi_M,J_M`
together without changing :math:`\chi_M`. The converse does not hold:
homogeneous scalar :math:`\delta\chi` is not sufficient to eliminate all
incoming vector fields at an oblique boundary. The factory returns named
``LinearMap`` objects in an ordinary dictionary:
``admittance``, ``current_moments``, ``incoming_voltage``, and
``electric_remainder``. The last retains the tangential reference E not
represented by the scalar voltage fit. It must not be silently discarded:
it includes rotational E needed for changing normal B, as well as spatially
unresolved gradients. The fixed-normal correction condition is separate
from the scalar FAC load, not a claim of complete transparency.

``prepare_magnetic_correction`` implements reference subtraction over one
interval of constant operator/forcing and linearly interpolated reference.
There is no numerical differentiation or extra state. Writing
:math:`x_M(t)=x_{M,0}+st` and :math:`y=x-x_{M,0}` gives

.. math::

   \dot y=Ay+Ax_{M,0}+f,\qquad \delta x=y-st.

The ordinary Kompe integrator advances :math:`y`; the returned samples are
corrections. This retains the full reference residual without a new
time-dependent ODE implementation. Error tolerances apply to the magnetic
change :math:`y` in its physical units, not to the possibly much smaller
correction alone. Split at actual reference, conductance, or forcing knots;
output sampling does not select when a new input starts acting. For example,
once the magnetic space and compatible reference history are available:

.. code-block:: python

   from pynamit.simulation.electrodynamics.induction import (
       prepare_magnetic_correction,
   )

   # t is seconds relative to this physical input interval.
   reference_rate = (reference_end - reference_start) / duration
   advance = prepare_magnetic_correction(
       A, forcing, reference_start,
       reference_rate=reference_rate, method="exponential",
   )
   for correction in advance(initial_correction, sample_offsets):
       # Keep correction and reference separately; their sum is total.
       ...

An explicitly stationary reference uses a zero rate. A reference with only
one saved sample supplies no measured time derivative. Never extrapolate it
or silently assume a stationary history. A discontinuous reference is a
coordinate change: the correction must jump by minus that reference jump
if the physical total is to remain continuous. Neither factory edits MAGE
data, selects a reference background/frame, or infers the magnetic
coordinates from raw boundary snapshots.

An interior MAGE reference trajectory is **not required to evolve the total
gap solution**. Compatible reference boundary fields supply the incoming
voltage and prescribed outer normal B; the ionospheric inputs supply the
sheet law. An interior reference is needed only to report an interior
reference/correction split. This distinction avoids inventing a volume
reference from boundary snapshots.

Weak induction from magnetic energy
-----------------------------------

The new ``magnetic_energy_evolution_operators`` implements a Galerkin
formulation, derived here from Faraday's law. It avoids fitting a redundant
stack of pointwise ribbon equations. Let the retained magnetic field be
:math:`\mathbf b=\sum_k x_k\mathbf b_k`, with admissible test fields
:math:`\mathbf v` satisfying

.. math::

   \nabla\cdot\mathbf v=0,\qquad
   \nabla\times\mathbf v/\mu_0=\alpha_v\mathbf B_0

in the gap, and a potential continuation below the sheet. Their outer
normal-field trace is zero. The ideal-gap condition is
:math:`\mathbf E\cdot\mathbf B_0=0`. Integrating
:math:`\mathbf v\cdot\dot{\mathbf b}=-\mathbf v\cdot\nabla\times\mathbf E`
over the gap and the lower region gives

.. math::

   \frac{1}{\mu_0}\int\mathbf v\cdot\dot{\mathbf b}\,dV
   =-\int_I\mathbf K[\mathbf v]\cdot\mathbf E_I\,dS
    +\frac{1}{\mu_0}\int_M(\mathbf n\times\mathbf v)\cdot\mathbf E_M\,dS.

The volume term vanishes by field alignment. The inner boundary terms
combine into the sheet-current jump; :math:`\mathbf n` at M points outward
from the gap. For curl-free upper surface E,
:math:`\mathbf E_{M,t}=-\nabla_S\phi`, surface integration by parts changes
the last term to :math:`-\int_M\phi j_n[\mathbf v]\,dS`.
This is compatible with fixed outer normal field, not an independently
prescribed time-dependent normal trace.

Define the magnetic-energy metric :math:`H`, sheet-current map :math:`K`,
sheet-area inner product :math:`S`, and upper current-moment map :math:`J`:

.. math::

   H_{kl}=\frac{1}{\mu_0}\int\mathbf b_k\cdot\mathbf b_l\,dV,
   \qquad U=\tfrac12 x^T H x,
   \qquad (Jx)_k=\int_M Y_k j_n[x]\,dS.

Here :math:`Jx` contains **amperes dual to voltage coefficients**, not
current-density coefficients. With sheet resistance :math:`R`, wind/other
electric forcing :math:`E_f`, and the boundary law
:math:`Jx=Y_A(\phi-\chi)`, the compiled equation is

.. math::

   \boxed{H\dot x=-K^T S(RKx+E_f)
                  -J^T(Y_A^{-1}Jx+\chi).}

Its energy identity is

.. math::

   \dot U=-(Kx)^T SR(Kx)-(Jx)^TY_A^{-1}(Jx)
           -(Kx)^TSE_f-(Jx)^T\chi.

Pedersen resistance dissipates, antisymmetric Hall resistance does no work,
and a positive boundary admittance removes energy. A closed segment has
no upper term: both ionospheric footprints contribute to the same magnetic
coordinate's sheet work. No duplicated hemisphere state is needed.

The factory accepts ordinary ``LinearMap`` objects and produces the fixed
evolution and forcing maps before integration. Each metric is solved once;
declared diagonal metrics stay vectors. There is no SVD truncation,
pseudoinverse, regularization, or automatic current balancing. Callers
choose a gauge-free, current-compatible magnetic space. This makes energy
balance transparent, but **energy stability alone does not prove local
Faraday or force-free accuracy** of an approximate spatial representation.

For a discrete test field whose current is not exactly field-aligned,
define :math:`\boldsymbol\epsilon_v=\nabla\times\mathbf v/\mu_0-
\alpha_v\mathbf B_0`. The full integration-by-parts identity contains
the additional term

.. math::

   -\int_{\rm gap}\mathbf E\cdot\boldsymbol\epsilon_v\,dV.

An uncorrected boundary-only assembly omits it. Small magnetic-field
error alone need not control this curl error. The connected-current
``DipoleCurrentBasis`` now retains this term without introducing a volume
electric-field state. Its direct toroidal reconstruction already gives
the radial and horizontal curl-free current, so the remaining error has
the form

.. math::

   \boldsymbol\epsilon_v=\widehat{\mathbf r}\times\nabla_\Omega D_v.

Angular integration by parts and radial Faraday give

.. math::

   \int\mathbf E\cdot\boldsymbol\epsilon_v\,d\Omega
      =-\int D_v\,\operatorname{curl}_\Omega\mathbf E\,d\Omega
      =\int r D_v\dot b_r\,d\Omega.

Consequently the setup computes

.. math::

   C_{vw}=\int_a^{R_M}\int r^3D_v b_{r,w}\,d\Omega\,dr,
   \qquad (H+C)\dot y=\text{sheet and upper boundary work}.

``gap.volume_induction`` is this fixed operator. Its normal-test rows
vanish, preserving both surface Faraday equations. For independently
prescribed outer normal field :math:`z`, its separate columns contribute
:math:`-C_{xz}\dot z` to the forcing as well. SH orthogonality handles
the angular pairing; radial and source quadrature remain explicit.
The cap projection's logarithmic grazing limit is integrated, not clipped.

The physical energy remains :math:`y^THy/2`. In general :math:`C` is
nonsymmetric, and the energy budget must retain signed volume work
:math:`y^TC\dot y`. Do not symmetrize it or count it as dissipation.
The diagnostics report this work, the uncorrected boundary-only residual,
and the corrected energy and full induction-equation residuals separately.

This repairs the omitted weak term, not the reconstructed current itself.
The older nonaxisymmetric patch space has radial and curl-free errors
too; this DF-only correction does not apply to it. Nonaxisymmetric junction
columns now use the same solenoidal toroidal/poloidal representation
as field evaluation and energy. Local current and both oriented ribbon residuals
must therefore be checked independently. Neither adding damping nor
passing the corrected energy identity establishes full gap convergence.

.. _gap-residual-work:

Finite-space residual work is not an extra closure
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The substitution defining :math:`C` assumes radial Faraday. For the
actual residual :math:`\mathbf F=\dot{\mathbf b}+\nabla\times\mathbf E`,
angular integration by parts instead gives the exact decomposition

.. math::

   \int_{\rm gap}\mathbf E\cdot\boldsymbol\epsilon_v\,dV
      =(C\dot y)_v-I_v,\qquad
   I_v=\int_a^{R_M}\int r^3D_v F_r\,d\Omega\,dr.

Thus :math:`C` is the correct coefficient of the magnetic rate, but
using :math:`C\dot y` as the entire volume work is exact only when
the omitted pairing vanishes. At finite normal degree, vanishing SH
equations alone do not establish this for the actual residual.

There is a useful boundary representation of :math:`I_v`. Assume a
fixed, divergence-free, nonzero background field, a solenoidal magnetic
rate, and **exact** ideal ribbon transport. In field-line coordinates
:math:`(s,u^1,u^2)`, the enforced equations are
:math:`F\cdot(\mathbf X_s\times\mathbf X_i)=0`. Hence
:math:`\mathbf F=\lambda\mathbf B_0`; taking its divergence gives
:math:`\mathbf B_0\cdot\nabla\lambda=0`. At a nongrazing inner seed,

.. math::

   \lambda={F_{r,I}\over B_{0r,I}},\qquad
   [\lambda]=\mathrm{s}^{-1}.

Let :math:`S_*` contain one seed per segment, and let :math:`\ell` be
positive arc length from that seed to the other endpoint. Flux-tube
volume is :math:`dV=|B_{0r,I}|\,dS_I\,d\ell/|\mathbf B_0|`.
Since the path initially leaves the inner sphere, its tangent is
:math:`\operatorname{sgn}(B_{0r,I})\mathbf B_0/|\mathbf B_0|`.
The signs therefore give

.. math::

   I_v=\int_{S_*}F_{r,I}W_v\,dS_I,\qquad
   W_v=\operatorname{sgn}(B_{0r,I})
       \int_{\rm line}rD_v{B_{0r}\over|\mathbf B_0|}\,d\ell
      =\int_{\rm seed}^{\rm end}rD_v\,dr.

The last integral is **oriented**, including the decreasing-radius
branch of a closed line. Thus a cap has
:math:`W_v=\int_a^{R_M}rD_v\,dr`, whereas a closed line seeded in the
north has
:math:`W_v=\int_a^{r_{\rm apex}}r(D_{v,N}-D_{v,S})\,dr`.
No division by the grazing field remains in this weight. These are
identities on regular segments; junction distributions and their
one-sided traces require their separate interface accounting.

An angular :math:`H^{-1}` residual does not automatically bound this
work. After extending the seed weight to the inner sphere, a mean-free
residual permits

.. math::

   |I_v|\leq4\pi a^2
      \|F_{r,I}\|_{\dot H^{-1},{\rm angular\ RMS}}
      \|\nabla_\Omega W_v\|_{{\rm angular\ RMS}},

**provided** the extended weight belongs to :math:`H^1`; a nonzero
mean contributes its separate pairing. North-only seeding of closed
lines can give a jumping weight at a cap/closed footprint. Using both
hemispheres' branch weights avoids that particular seed selection only
if the transported fields are compatible where the branches meet.
Otherwise a missing interface jump is being hidden, not bounded.
Uniform regularity and convergence of the actual weights must be checked.

Nor is adding :math:`+I_v` alone an exact finite-space repair. For a
zero-normal-trace current test :math:`\mathbf v` (whose below-sheet
field is zero), the complete magnetic integration-by-parts identity is

.. math::

   ((H+C)\dot y)_v
      =-\mathcal B_v^{\rm rec}+I_v+\mathcal J_v,\qquad
   \mathcal J_v={1\over\mu_0}\int_{\rm gap}\mathbf v\cdot\mathbf F\,dV.

Here :math:`\mathcal B_v^{\rm rec}` is the positive sheet/upper work
pairing with the **reconstructed** electric traces. If those differ
from the imposed other-end sheet or upper law, comparison with
:math:`-\mathcal B_v^{\rm prescribed}` includes the further term
:math:`-(\mathcal B_v^{\rm rec}-\mathcal B_v^{\rm prescribed})`.
The volume residual has its own pullback,

.. math::

   \mathcal J_v=\int_{S_*}F_{r,I}Z_v\,dS_I,\qquad
   Z_v={1\over\mu_0}\int_{\rm seed}^{\rm end}\mathbf v\cdot d\mathbf x.

Consequently a small :math:`I_v` alone does not control the complete
work discrepancy. The line-integrated weights are useful precomputable
diagnostics requiring no new states. Any proposed finite-space operator
change must be derived from the complete residual and endpoint identity,
not by cancelling the measured sheet residual or adding only :math:`I_v`.
No such change is implemented here.
``tests/test_gap_residual_work.py`` checks this accounting independently
with a static magnetic field and a manufactured ideal E for which
:math:`\mathbf F\ne0`. Both volume terms and boundary work are nonzero;
analytic integrals and oriented cap/closed pullbacks agree for both
dipole polarities, including exact closed-line apex samples.

.. _gap-modified-tests:

Modified magnetic tests and normal-trace compatibility
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

There is a second derivation of :math:`H+C` that does not first assume
the actual radial Faraday residual to be zero. For the same horizontal-DF
current defect, define

.. math::

   \mathbf u_v={\mathbf v\over\mu_0}
                  +rD_v\widehat{\mathbf r},\qquad
   \nabla\times(rD_v\widehat{\mathbf r})
      =-\widehat{\mathbf r}\times\nabla_\Omega D_v.

Then :math:`\nabla\times\mathbf u_v=\alpha_v\mathbf B_0`.
The added radial field leaves both tangential boundary traces unchanged.
Testing Faraday with :math:`\mathbf u_v` and using
:math:`\mathbf E\cdot\mathbf B_0=0` therefore gives exactly the corrected
work equation. This is a **Petrov--Galerkin interpretation**: the magnetic
trial fields and the fields used to test Faraday are different. It does
not change the physical energy metric or prove stability or convergence.

An independent exact-current comparison makes the remaining compatibility
condition precise. Suppose :math:`\mathbf v` is zero-normal at both
spheres and :math:`\mathbf w_v` is the exact, solenoidal zero-normal
field with the same current:

.. math::

   {\nabla\times\mathbf w_v\over\mu_0}=\alpha_v\mathbf B_0,
   \qquad\nabla\cdot\mathbf w_v=0,\qquad
   \mathbf w_v\cdot\mathbf n=0.

For regular compatible fields on the simply connected spherical shell,
their curl-free difference is a gradient,
:math:`\mathbf u_v=\mathbf w_v/\mu_0+\nabla\chi_v`.
For a solenoidal magnetic rate, :math:`\nabla\cdot\mathbf F=0`, so

.. math::

   \boxed{\mathcal R_{u_v}-\mathcal R_{w_v}
       =\int_{\partial V}\chi_v\,\mathbf F\cdot\mathbf n\,dS,}
   \qquad\mathbf F=\dot{\mathbf b}+\nabla\times\mathbf E.

Here each :math:`\mathcal R` includes its own magnetic-rate volume
pairing and its own sheet/upper electric work, with the same actual
electric traces. The inner sphere contributes
:math:`-a^2\int\chi_{v,I}F_{r,I}\,d\Omega`; the outer sphere contributes
:math:`+R_M^2\int\chi_{v,M}F_{r,M}\,d\Omega`.
No ribbon-transport assumption is needed for this identity. If a
transported E disagrees with an imposed endpoint law, that boundary
mismatch must still be included in its corresponding residual.

The normal columns of the existing volume-induction operator provide a
separate check on the same trace moments. For canonical normal harmonic
coefficients :math:`q_n` and :math:`z_n`, orthogonality of zero-normal
solenoidal fields to potential fields gives

.. math::

   C_{v,q_n}=-a^2\int\chi_{v,I}Y_n\,d\Omega,\qquad
   C_{v,z_n}=R_M^2\int\chi_{v,M}Y_n\,d\Omega.

Thus satisfying the retained normal equations removes this discrepancy
only if they also test the required boundary traces of :math:`\chi_v`.
A solved matrix equation alone does not imply that condition. This is
a finite-space consistency issue, not a missing volume electric-field
state or a reason to add an empirical correction. For singular junction
fields, admissible traces and interface contributions require their own
analysis; this regular-field argument is not a junction convergence proof.

``test_corrected_current_test_differs_only_by_normal_faraday_trace``
checks the identity using an independently known smooth current
:math:`\alpha\propto f^{5/2}\cos\varphi`. It freezes the current fields,
two radial cells, degree-five normal/poloidal SH continuation and all
quadratures; the direct toroidal field is not SH-truncated.
A smooth ideal sheet drive has radial curl only in degrees one, three
and five. With only degree-one normal coordinates, the assembled equation
is solved to rounding accuracy, but the exact-current test has a residual
of about **5.6%** of the sum of the absolute volume and boundary work.
The boundary :math:`\chi_v F_n` term accounts for that discrepancy to
rounding accuracy. Retaining normal degrees through five reduces the
exact-current residual below :math:`10^{-10}` on the same scale, without
changing the current fields, boundary law or solver.

This demonstrates one concrete mechanism for passing a matrix check while
failing an independent physical check. It does **not** establish that this
mechanism accounts for all native-event ribbon residuals, or that merely
increasing the normal SH degree will resolve the cap/closed junction.

.. _gap-convergence-audit:

Pseudospectral convergence and radial energy defects
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The experiments do not show a universal failure of SH or PFAC. These
are different numerical questions:

* The original PFAC operator evaluates a specified compatible current
  along field lines, analyzes its horizontal components in SH, and
  integrates their magnetic response with radial midpoint quadrature.
  This is the construction in `Appendix C4 of Laundal et al. (2025)
  <https://angeo.copernicus.org/articles/43/803/2025/>`_. It is a forward
  current-to-field map, not the evolving FAC boundary problem.
* The experimental ``DipoleGap`` combines connected flux polynomials and
  longitude Fourier modes with SH normal fields. It integrates the
  toroidal magnetic field directly, without an SH truncation of its
  cusp. The horizontal divergence-free source is SH-projected at radial
  midpoints and constant in each cell. Its radial magnetic Green
  integrals are exact for that *approximated* source, not the original
  continuously varying current.
* The evolution is a weak, modified-test discretization, assembled with
  spectral evaluation/projection and quadrature. It uses pseudospectral
  operations but is not the original PFAC algorithm applied unchanged
  to a larger state.

An independent smooth dipole current, :math:`\beta=f^{5/2}\cos\varphi`,
has a known zero-normal magnetic reconstruction from the Poisson
solution in ``check_current_potential.py``. Degree six resolves the
angular source. The existing PFAC operator's relative errors with
8, 16, 32 and 64 radial midpoint cells are respectively
**2.140%, 0.5446%, 0.1368%, 0.03424%**. This is second-order convergence
for this compatible source. The regression
``test_pfac_dipole_response_converges_to_exact_smooth_current_field``
preserves this independent comparison.

A second comparison holds the *physical trial space* fixed: degree-16
normal harmonics with orders through one, and six exact global current
fields :math:`f^{1/2+k}\cos\varphi,f^{1/2+k}\sin\varphi`,
:math:`k=0,1,2`. Their independent zero-normal Poisson solutions define
a passive Galerkin model with :math:`C=0`; the exact current magnetic
energy is integrated separately. Pulling the actual ``DipoleGap``
matrices back to the same current subspace, with degree-six auxiliary
magnetic harmonics, gives:

.. list-table:: Evolution convergence in the exact physical-energy norm
   :header-rows: 1

   * - Radial cells
     - Relative operator error in A
     - Norm of propagator difference at 10 s
   * - 8
     - 0.001054
     - 0.003625
   * - 16
     - 0.0002660
     - 0.0009142
   * - 32
     - 0.00006666
     - 0.0002290

The energy-metric error and :math:`C` also decrease at second order.
The geometry is :math:`a=6.5\times10^6` m,
:math:`R=9.5671497975\times10^6` m, :math:`\mathcal M=-8\times10^{15}`
T m³, :math:`v_A=10^6` m/s, with :math:`\eta_P=0.1` and
:math:`\eta_H=0.06` ohm. The regression
``test_radial_refinement_converges_to_exact_current_galerkin_evolution``
checks all four quantities. It excludes the singular cap/closed junction
and does not prove convergence for arbitrary input.

Physical-energy decay is a separate acceptance check. For
:math:`H=LL^T`, introduce :math:`u=L^Tx` and
:math:`A_H=L^TAL^{-T}`. Then

.. math::

   \sup_{x\ne0}{\dot U\over U}
      =\lambda_{\max}(A_H+A_H^T),\qquad
   \sup_{x(0)\ne0}{U(t)\over U(0)}
      =\sigma_{\max}(e^{tA_H})^2.

Negative real parts of every eigenvalue of A are insufficient: a
non-normal operator can transiently increase *physical* magnetic
energy. In the unforced continuum problem, passive sheet and upper
loads require non-increasing energy. The finite reconstruction's signed
:math:`-x^TC\dot x` work is not automatically passive.

The audit found actual counterexamples. With normal/magnetic degree 32,
current degree 20, longitude order one and 32 uniform radial cells,
all eigenvalues have negative real parts, but the maximum energy ratio
at one second is **2.467**. Replacing only the radial cell edges by

.. math::

   r_i=a+{R-a\over2}\left[1-\cos\left({\pi i\over N_r}\right)\right]

reduces that ratio to **0.9847** and makes the instantaneous energy
derivative negative for every state. These are still piecewise-constant
radial sources, not a new radial spectral algorithm. Clustering only at
the upper boundary did not suffice. Raising angular quadrature from
128 to 192 and radial integration order from 12 to 24 changes these
ratios by less than :math:`3\times10^{-6}`; the defect is not an
energy-quadrature artifact. This supports resolving both radial
boundaries, not a guarantee for every current degree or geometry.

The same distinction appears with the native MAGE load and fixed input
fit. At settings ``48 12 48 32 96`` (normal degree, current degree,
magnetic degree, radial cells, angular quadrature), there are 939
states. Uniform versus cosine radial edges give:

.. list-table:: Native-load, unforced reference-operator audit
   :header-rows: 1

   * - Radial edges
     - Largest eigenvalue real part (1/s)
     - Maximum instantaneous Udot/U (1/s)
     - Maximum U(1 s)/U(0)
   * - Uniform
     - -0.01265
     - +0.5278
     - 1.4694
   * - Cosine
     - -0.01262
     - -0.02193
     - 0.9781

These maxima concern arbitrary unforced states, not the driven native
trajectory. Radial clustering **does not solve the native ribbon
problem**: final total-response cap residuals remain about 714
microvolt/m, roughly 100% of the required inductive change, and
closed-line residuals remain about 10 microvolt/m, roughly 94%.
The unchanged cap error and small closed-line change distinguish this
closure error from the radial passivity defect. The production guard
therefore remains necessary.

Further matched refinements separate the current and magnetic spaces.
With cosine radial edges, increasing normal/magnetic degree from 48 to
96 (and angular quadrature to 128), while retaining current degree 12,
changes the final cap error only from 714 to 712 microvolt/m; the
closed-line error falls from 10.0 to 4.47 microvolt/m. Holding these
finer settings fixed and increasing **only current degree to 24**
reduces the cap error to 12.48 microvolt/m, about a factor of 57. The
closed-line error changes to 4.01 microvolt/m.

However, the finer current space again permits unforced energy growth:
the maximum one-second energy ratio is 1.705, despite all eigenvalues
having negative real parts. Radial clustering is therefore not a
resolution-independent cure. The finite equation residual is below
:math:`3\times10^{-14}` and the exponential/DOP853 history comparison
below :math:`8\times10^{-11}` in this case; solving or integrating the
same matrices more accurately will not resolve these spatial defects.
Both final ribbon errors also remain comparable to the required small
inductive changes. These experiments show distinct, interacting
resolution requirements, not a converged native solution. Reproduce
the last pair with ``--resolution 96 12 96 32 128`` and
``--resolution 96 24 96 32 128``, keeping all other options below fixed.

Doubling only the latter run's radial cells from 32 to 64 restores
unforced contraction: the maximum instantaneous energy rate is
**-0.02099/s**, and the maximum one-second energy ratio is **0.9786**.
The final ribbon residuals nevertheless remain **12.4765 microvolt/m**
on caps and **4.0073 microvolt/m** on closed lines, essentially unchanged.
This is a particularly clean separation of the radial passivity defect
from the remaining endpoint-closure error. No damping or change in
boundary physics was used. The matrix residual is below
:math:`4\times10^{-14}` and the time-integrator comparison below
:math:`3\times10^{-11}`; neither is a substitute for the ribbon check.

Two further refinements keep the same prepared native input, local
boundary law, initial-equilibrium procedure and comparison ribbons.
Increasing current degree to 36 also uses 128 radial cells to resolve
its induction pairing. Increasing angular degree instead retains
current degree 24 and 64 radial cells, and doubles angular quadrature.
All three cases below have a negative maximum instantaneous unforced
energy rate for both the original and changed conductance.

.. list-table:: Final total-response errors, with cosine radial cells
   :header-rows: 1

   * - Settings (normal/current/magnetic/cells/quadrature)
     - Cap ribbon error, microvolt/m
     - Closed ribbon error, microvolt/m
     - Fixed-footprint weak error, nT/s
   * - 96 / 24 / 96 / 64 / 128
     - 12.4765
     - 4.0073
     - 0.0031780
   * - 96 / 36 / 96 / 128 / 128
     - 12.3715
     - 3.9091
     - 0.0031472
   * - 192 / 24 / 192 / 64 / 256
     - 5.5242
     - 0.7470
     - 0.00043048

The footprint error is the maximum absolute residual against the same
normalized, smooth five-degree footprint tests, not a pointwise FAC
norm. The angular refinement improves these weak tests and the endpoint
E tests substantially; the extra current/radial resolution alone does
not. The finer angular run's cap and closed errors are still **68.7%**
and **54.9%** of their respective required inductive changes. Its
correction-only errors are 0.719 and 0.174 microvolt/m (63.8% and 27.0%
of the correction's required changes). It is not an accepted solution.

Nor do all diagnostics improve monotonically: the initial-reference
pointwise normal-Faraday residual RMS increases from 0.1563 to 0.2411
nT/s under that angular refinement, while the fixed weak tests improve.
The independently tested H-minus-one residual above the retained band
also remains substantial. Singular-interface spectral approximations
need field, weak-derivative and endpoint checks separately; a smaller
matrix residual or one improving norm is not a general convergence
certificate. These results favor resolving the angular current/normal
field cancellation, rather than changing Faraday's law, but do not yet
establish the full limiting electric-field reconstruction.

.. _gap-trace-compatibility:

Separating normal-trace and remaining ribbon errors
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

An independent surface Helmholtz calculation now makes that diagnosis
more specific. Write :math:`P_{\rm df}` for the whole-sphere tangential
divergence-free projection. At a sphere of radius r, the saved normal
magnetic rate fixes its Faraday-compatible electric part uniquely:

.. math::

   \mathbf E_{\rm df}^{F}
      =r\sum_{n,m}{\dot q_{nm}\over n(n+1)}
            \widehat{\mathbf r}\times\nabla_\Omega Y_{nm},
   \qquad
   \delta\mathbf E_h=P_{\rm df}\mathbf E_h-\mathbf E_{\rm df}^{F}.

Here :math:`\operatorname{curl}_S(\widehat{\mathbf r}\times
\nabla_\Omega Y_{nm})=-n(n+1)Y_{nm}/r`. The sign, radius factor and
both boundary normal rates are independently tested. The projection
uses the Fourier Green function of the spherical Laplacian, integrating
by parts against the actual electric field. It has **no latitude SH
cutoff** and never differentiates a jump. Its Gaussian quadrature splits
at physical footprints and evaluation latitudes. Analytical CF/DF
fields, including a continuous scalar potential with a kink, test both
real Fourier phases and the Green derivative's local term.

At the fixed nongrazing endpoints, complete each diagnostic difference
with :math:`\delta E_r=-\mathbf B_{0h}\cdot\delta\mathbf E_h/B_{0r}`.
For the original signed vector ribbon residual
:math:`\mathbf r=T\mathbf E_{\rm start}+I\dot{\mathbf b}
-\mathbf E_{\rm end}`, report

.. math::

   \mathbf r_{\rm normal}=T\delta\mathbf E_{\rm start}
                                  -\delta\mathbf E_{\rm end},\qquad
   \mathbf r_{\rm remaining}=\mathbf r-\mathbf r_{\rm normal}.

This is **error attribution, not a replacement electric field or a
modified evolution equation**. Neither piece is required to be an
independently admissible ideal field at grazing; their pointwise ideal
completion is used only at the nongrazing probes. The remaining error
can include coupled consequences of underresolution, not just a pure
current-basis error. The original residual and both signed contributions
are retained. Their norms must not be subtracted as if they were scalars.
The diagnostic also keeps :math:`T\delta E_{\rm start}` and
:math:`-\delta E_{\rm end}` separately, expressed in the end-point
frame. On caps these identify the ionospheric and upper-boundary
errors, respectively; on closed lines they identify the two ionospheres.
They add as vectors, not as RMS values. An independent axisymmetric
benchmark deliberately reduces the magnetic rate to 30% while retaining
E and verifies each signed 70% endpoint contribution before cancellation.
The native diagnostic enables this calculation with ``--trace-order``;
its Fourier-order contract is satisfied by the experiment's uniform
conductances and axisymmetric load, not arbitrary material laws.

Replaying the **final correction**, without solving or changing any
native history, gives these RMS values in microvolt/m:

.. list-table:: Signed normal-Faraday attribution of saved native corrections
   :header-rows: 1

   * - Settings (normal/current/magnetic/cells/quadrature)
     - Original cap / closed error
     - Normal contribution, cap / closed
     - Remaining error, cap / closed
   * - 96 / 24 / 96 / 64 / 128
     - 2.83466 / 0.933631
     - 2.80478 / 0.932773
     - 0.411309 / 0.0418877
   * - 96 / 36 / 96 / 128 / 128
     - 2.87915 / 0.909897
     - 2.84872 / 0.909872
     - 0.421553 / 0.00245381
   * - 192 / 24 / 192 / 64 / 256
     - 0.719135 / 0.173735
     - 0.598733 / 0.148774
     - 0.398675 / 0.0902015
   * - 192 / 48 / 192 / 128 / 256
     - 0.604784 / 0.184372
     - 0.576774 / 0.183821
     - 0.181988 / 0.0138147

The physical endpoint fields replay to within ``2.7e-18 V/m``. For the
two degree-192 rows, doubling the new quadrature order from 48 to 96
changes the signed contribution by less than ``9e-19 V/m``. Normal underresolution
accounts for almost all the longitude-component error, but a meridional
error remains, particularly on caps. Current refinement markedly reduces
the closed-line remainder at normal degree 96; it does not resolve the
cap remainder. At normal degree 192, doubling both the current degree and
cell count reduces the remaining cap/closed error by factors 2.19/6.53,
but leaves the normal contribution almost unchanged on caps and larger
on closed lines. The final raw correction residual is still 60.59%/28.15%
of the required inductive change on cap/closed lines. Neither normal nor
current refinement alone is a complete remedy. These four rows do not
constitute a controlled joint convergence sequence, and none is an
acceptance certificate.

The final two cases' sampled correction histories differ by only
0.0236%, 0.0441% and 0.0352% in inner Br, outer Br and sheet K,
respectively, using each quantity's peak whole-history global RMS as
the denominator. This does not certify the smaller inductive signal.
In the larger case the discrete equation residual is ``4.4e-14`` and
exponential versus DOP853 history discrepancy ``1.6e-10``. The final
fixed-footprint weak residual remains ``4.294e-4 nT/s``. Time integration
and a visually stable field history therefore do not explain away the
unresolved spatial equations or the energy-growth failure below.

Separating the last case's normal contribution by endpoint gives
**0.577295 microvolt/m** from the transported ionospheric trace on
caps and **0.00297268 microvolt/m** from the upper trace. The combined
normal contribution is 0.576774 microvolt/m. The ionospheric trace,
not the upper normal-field resolution, dominates this particular
cap diagnostic. On closed lines the two footpoint contributions are
0.865392 and 0.791952 microvolt/m, but their signed combination is
only 0.183821 microvolt/m. This cancellation makes the net ribbon
error insufficient to characterize each boundary's normal Faraday
error. It does not remove the independent current-space remainder or
the unforced energy-growth failure.

A separate **conditional** inner-normal solve freezes the first
degree-192 native reference's currents, junction and outer normal field.
Increasing only the inner normal degree from 192 to 384 to 768 reduces
the fixed-footprint weak residual from ``5.317e-4`` to ``2.350e-5`` to
``1.788e-6 nT/s``. Point-curl RMS is respectively 0.2411, 0.2412 and
0.1671 nT/s. These are not coupled trajectories. They demonstrate why a
pointwise derivative is an unreliable sole acceptance criterion for
the sharp trace cancellation.

The existing independent footprint-shaped normal modes also give a
useful approximation check. Relative to that conditional degree-768
solution, truncation to degree 192 loses 1.116% in the L2 norm of the
**normal-induced sheet current**. Adding the 42 independent footprint
modes from ``dipole_normal_embedding`` reduces the error to 0.02012%.
Both the best approximation in that physical norm and a conditional
Hall-coupled Galerkin solve give this error. The current source is frozen
in both comparisons; this is not an evolving-gap convergence result.
The footprint amplitudes remain independent unknowns, not prescribed
functions of FAC. This supports testing a better-matched normal space,
not changing the magnetic boundary law or filtering the electric field.

An explicit counterexample in ``test_dynamic_normal_cusp.py`` makes
the distinction exact. If :math:`h=\operatorname{sign}(\sin x)` and
:math:`h_N=(4/\pi)\sum_{j=0}^{N-1}\sin((2j+1)x)/(2j+1)`, then
:math:`E_N=h-h_N` tends to zero in L2 and away from jumps. Nevertheless,
at :math:`x=\pi/4` and :math:`N=4k+1`,
:math:`E_N'=-2\sqrt{2}/\pi` for every N. Its derivative tends to zero
weakly, with H-minus-one norm equal to the vanishing L2 norm of E_N.
This does not excuse finite field or ribbon errors; it prevents a
nonconvergent derivative diagnostic from being mistaken for failure
of Faraday's law itself.

The current-field Green integration also contracts Jacobi/Legendre
polynomial moments in blocks of eight modes as they are generated.
Point evaluation and integration share one normalized recurrence.
This removes the large intermediate
latitude-by-source-quadrature-by-Fourier-order-by-polynomial-degree
array without changing quadrature nodes, fields, states or the energy
pairing. It is a setup optimization, not a new spectral approximation.
One warm CPU comparison of the same toroidal-map construction changed
NumPy time from 0.0959 to 0.0739 seconds (degree 48, longitude order 3,
quadrature 256, 72 latitudes). Traced NumPy allocation peak fell from
88.2 to 50.6 MB. A smaller JAX-CPU case (degree 12, order 2, quadrature
32, 17 latitudes) changed from 0.0227 to 0.0185 seconds. Relative field
array differences were below ``3e-16``. These are local setup timings,
not complete-run or GPU-memory benchmarks. Physical curl, orthonormality,
energy and reconstruction tests remain the independent correctness checks.

A further joint refinement to normal/current/magnetic degrees
192/48/192, 128 cosine-spaced cells and quadrature order 256 exposes
an additional acceptance failure. Its reference evolution has negative
eigenvalue real parts (largest ``-0.01248 /s``), but maximum instantaneous
magnetic-energy growth ``0.5583 /s`` and maximum one-second energy ratio
1.5104. The changed-conductance evolution likewise permits a ratio
1.5175. These are unforced, physical-energy diagnostics, not native
forcing or a time-integrator artifact. This discretization is **not
accepted** even if its particular forced history looks smooth. More
current coordinates do not automatically make an insufficiently resolved
magnetic reconstruction more faithful.

A smaller controlled experiment isolates a radial effect without
changing the boundary law or currents. It uses the same native radii,
dipole moment and loads, normal and magnetic degree 48, Fourier order
one, angular/source quadrature 64, and radial quadrature 12. Only the
cosine-spaced cell count changes within each row:

.. list-table:: Maximum unforced Udot/U, in inverse seconds
   :header-rows: 1

   * - Current degree
     - 16 cells
     - 32 cells
     - 64 cells
   * - 8
     - -0.0233365
     - -0.0233676
     - -0.0233643
   * - 16
     - +0.1000203
     - -0.0231789
     - -0.0233458

An independent generalized eigenproblem,
:math:`(A^TH+HA)v=\lambda Hv`, and the direct Rayleigh quotient give
the same rates. Radial refinement therefore removes artificial energy
growth in this controlled case. It does not establish a sufficient
cell count for the larger case or convergence of native electric
ribbons. Stability and endpoint consistency remain separate checks;
neither unstable directions nor unresolved electric fields are removed.

Radial placement can also resolve a growth direction without adding
cells. A second controlled test keeps normal degree 48, current-field
degree 96, Fourier order one, boundary/source order 96 and radial
quadrature 12. In addition to cosine spacing in physical radius, it
tests cosine spacing in the natural dipole apex coordinate:

.. math::

   c_i={1+\cos(\pi i/N_r)\over2},\qquad
   r_i=R-(R-a)c_i^2.

The cells cluster quadratically toward the lower sphere and quartically
toward the grazing upper sphere. This is a coordinate choice for the
existing piecewise-constant source reconstruction, not smoothing or a
new magnetic state. The current coordinates and boundary laws stay fixed.

.. list-table:: Maximum unforced Udot/U with the same cell count, in inverse seconds
   :header-rows: 1

   * - Current degree / cells
     - Cosine in radius
     - Cosine in apex coordinate
   * - 16 / 16
     - +0.0945095
     - -0.0201760
   * - 24 / 16
     - +0.937747
     - +0.319193
   * - 32 / 32
     - +0.725761
     - -0.00398515

The first and last examples regain contraction without damping or
discarding modes. The middle example still fails, so this grid is not
a universal stability fix. The first pair has a regression checking
the generalized eigenproblem and the direct energy-rate quotient.
The diagnostic exposes this explicit choice as
``--radial-grid apex-cosine``; it does not change the default or enable
production curved evolution. Very strong clustering combined with
endpoint-concentrated quadrature can round an interior node to R.
That is an unusable floating-point quadrature, not a physical cutoff;
the existing grazing-source check rejects it rather than shifting it.

``check_mage_impedance.py`` offers ``--check-stability`` as an explicit
dense CPU diagnostic and ``--radial-grid cosine`` as a comparison.
It saves the actual radial edges; the independent normal-trace replay
uses those edges rather than assuming uniform cells. New NPZ reports
also retain ``input/time_seconds``, ``input/voltage_coefficients`` and
the fitted Kompe Helmholtz
arrays under ``input/tangential_magnetic_coefficients/RECONSTRUCTION``;
``input_degree`` and ``input_order`` specify their default SH basis.
The input clock is separate from the finer output sample clock.
An independent electric-boundary replay need not refit the input.
Reproduce the comparison by running this command with each radial grid:

.. code-block:: bash

   python -m scripts.tools.check_mage_impedance /path/to/Gamera_Dong \
       --run-log /path/to/Gamera_Dong/volt-019.out \
       --ionosphere-radius 6500000 --steps 1098 1099 1100 \
       --resolution 48 12 48 32 96 --input-degree 20 --input-order 3 \
       --radial-orders 1 --radial-quadrature-order 12 --ribbon-order 8 \
       --radial-grid cosine --check-stability --output /tmp/mage-cosine.json

Finally, singular-current norms must be chosen honestly. For a cap
current proportional to :math:`1/\sqrt{f_c-f}`, the current is locally
integrable but not square integrable. Its magnetic field can converge
in the energy norm while projected current RMS grows. A controlled
SH-16 to SH-256 comparison reduces magnetic-field relative L2 error
from 2.90% to 0.187% and current relative L1 error from 44.8% to 17.8%,
while current RMS increases. This is slow convergence of a singular
source, not universal divergence. It does **not** excuse the native
residuals measured on fixed off-interface ribbons.

Requirements for a direct ribbon discretization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A weighted endpoint-ribbon discretization with the same magnetic states
is an **unimplemented numerical alternative**, not another boundary
closure. A natural current-test one-form is
:math:`u_v=(\mathbf v/\mu_0+rD_v\widehat{\mathbf r})\cdot d\mathbf x`:
its curl is exactly :math:`\alpha_v\mathbf B_0` when the full defect
is retained. Locally write :math:`u_v=a_v+d\chi_v`; the transverse
primitive satisfies :math:`da_v=(M/a)\alpha_v\,df\wedge d\varphi`.
Taking :math:`a_v` from the canonical test field at the seed generally
gives **two** transverse components. A flux antiderivative with
:math:`a_f=0` is another gauge, but testing only the f ribbon residual
must not be described as full two-component closure.

For the endpoint covector residual
:math:`\mathcal R_i=e_i^+-e_i^-+\dot\Phi_i`, solenoidality implies

.. math::

   d\mathcal R=\mathcal F_+-\mathcal F_-,

where :math:`\mathcal F_\pm` are the endpoint normal-Faraday residual
two-forms pulled back with the **same label orientation**. Projected
surface equations do not make this difference vanish pointwise. Even
when it vanishes, the annular closed-line label region admits a
circulation proportional to :math:`d\varphi`, invisible to f-only tests.
It needs an explicit period condition or a demonstrated regular
shrinking-line limit. Cap pole regularity must likewise exclude singular
circulation and fix primitive integration constants.

Discrete gauge equivalence requires the :math:`\chi_v`-weighted endpoint
normal tests, including all edge terms. If they lie in the retained
normal-row span, ribbon rows differ from energy rows only by an
invertible row operation; otherwise the replacement is a different
Petrov--Galerkin method. Junction delta currents produce jumps in the
primitive and cannot lose their interface terms during integration by
parts. Before production, an isolated experiment must establish full
rank, compatibility without an untested circulation nullspace, the
physical-energy power identity/passivity, and independent analytic
benchmarks. Positive loads alone do not establish these properties.

Independent checks of the retained volume term
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The implemented :math:`H+C` formulation has an independent regression
using an instantaneous rigidly rotating dipole:
:math:`\mathbf E=-(\boldsymbol\Omega\times\mathbf r)\times\mathbf B_0`.
Its exact magnetic rate is potential, both normal traces are degree one,
and the connected-current rate is zero. With four radial cells the
uncorrected solve had a relative magnetic-rate energy-norm error of
0.62046, despite correct surface Faraday. The corrected solve converges
to that exact rate as the grazing quadrature is resolved. The regular
below-sheet continuation and tangential electric trace also agree; the
test does not require rotating a singular planetary source below the sheet.

An independent diagnostic avoids using the nonconforming test fields
themselves as the reference. ``weak_faraday_residual`` in
``scripts/tools/check_current_potential.py`` constructs exact fields
with zero normal trace at **both** spheres and evaluates

.. math::

   r_v=\frac{1}{\mu_0}\int_{\rm gap}v\cdot\dot b\,dV
       +\int_I K[v]\cdot E_I\,dS+\int_M\Phi_M j_r[v]\,dS.

The inputs are the actual sheet field and upper voltage from the history,
not an extra fit or the incoming characteristic. The potential magnetic
rate pairs to zero because these test fields are solenoidal with zero
normal traces. Angular orthogonality permits retaining only matching
low-degree modes in the volume integral; **the model is not filtered**.
The junction contribution uses its continuous magnetic-field pairing,
not the energy of point/ring quadrature sources.

The global tests use
:math:`\alpha_v\propto f^{|m|/2}P_k(2f-1)` with both longitude phases.
``regional_weak_faraday_residual`` adds independent axisymmetric tests
in the northern cap, southern cap and closed region. The cap tests use

.. math::

   v=F\nabla\varphi,\qquad
   F=a\beta f(1-f/f_c)^2 P_k(2f/f_c-1),\qquad f_c=a/R.

Outside the selected cap F is zero. F and its first derivative vanish
at the separator, so the test carries no hidden interface current;
its total cap current is zero. Its curl is exactly field-aligned and
its divergence and both normal traces are zero. These are **test
functions**, not smoothing imposed on the evolving current.

The closed-region tests use
:math:`F=a\beta fz^2P_k(2z-1)`, where
:math:`z=(f-f_c)/(1-f_c)`, and vanish outside the closed region.
They join with zero F and derivative at the separator, share both
ionospheric footprints and have no upper-boundary work. Their volume
integral includes the exact axisymmetric junction field. These regional
tests retain every axisymmetric SH degree of the model; they do not
use the global test family's low-degree shortcut.

For either test space, let :math:`G_{ij}=\int v_i\cdot v_j\,dV/\mu_0`.
The diagnostic measures the residual in the dual energy norm
:math:`\|r\|_{G^{-1}}=(r^TG^{-1}r)^{1/2}`. It reports two ratios:
``balance_relative_residual`` divides by the sum of the corresponding
volume, sheet and upper work norms; ``rate_relative_residual`` divides
by the volume-rate norm alone. When the latter is exactly zero, its ratio
is JSON ``null``, not zero, Infinity or a floored denominator.
Both ratios accompany raw moments and separate longitude-order or
connected-region norms. This
normalization is invariant under invertible rescaling of the tests;
it does not truncate singular values or change the solution. Exactly
zero histories report zero residual; near-zero signals must still be
interpreted using the accompanying absolute norms.

Large nearly cancelling boundary powers can make the balance-relative
residual much smaller than the rate-relative residual. Neither is a
full-state error bound, and the rate-relative ratio is not useful when the
rate itself is negligible. Keep both scales rather than interpreting a
small balanced-equation residual as equally accurate magnetic evolution.

These checks are stronger than algebraic energy balance, but neither
test family is complete. In particular, the regional tests are only
axisymmetric and smooth, and do not test every grazing/interface mode.
The native results and refinement controls are recorded in
:doc:`input_workflows`.

Independent tests recover the radial two-state equations with spatially
varying conductances. They also recover the exact axisymmetric, Hall-free
closed-dipole torsional equation. For a positive dipole moment
:math:`\mathcal M`, :math:`\mathbf b=F(\psi,t)\widehat{\varphi}/\varpi`,
and :math:`\mathbf E=-\Omega\nabla\psi`, it is

.. math::

   \mathcal J\dot F+(\mathcal R_N+\mathcal R_S)F
       =\Omega_{u,S}-\Omega_{u,N},\qquad
   \mathcal J=\frac{2r_{\rm eq}^2\cos\theta_0}{\mathcal M},
   \qquad
   \mathcal R_k=\frac{\eta_{P,k}|B_{0r,k}|}
                      {\mu_0\varpi_k^2 B_{0,k}^2}.

The energy metric per unit flux measure is :math:`\mathcal J/\mu_0`.
Reversing the signed dipole moment reverses the oriented wind drive,
not the positive damping. This test checks a curved inductive trajectory;
it is not a general MAGE event validation.

Oblique scalar Alfvén boundary
------------------------------

``alfven_surface_admittance_operator`` implements the weak scalar law

.. math::

   j_n=-\nabla_S\cdot
       [\boldsymbol\Sigma_A\nabla_S(\phi-\chi)],\qquad
   \boldsymbol\Sigma_A=
      \frac{|b_n|I_S+\mathbf b_t\mathbf b_t^T/|b_n|}{\mu_0v_A},

where :math:`b_n=\widehat{\mathbf B}_0\cdot\mathbf n` and
:math:`\mathbf b_t=P_S\widehat{\mathbf B}_0`. The eigenvalues along and
across :math:`\mathbf b_t` are respectively
:math:`1/(\mu_0v_A|b_n|)` and :math:`|b_n|/(\mu_0v_A)`.
These reciprocal obliquity factors follow from the outgoing transverse
shear-wave relation together with :math:`\mathbf E\cdot\mathbf B_0=0`.
The discrete operator pairs the extended perpendicular voltage gradient
with itself using weights :math:`dS|b_n|/(\mu_0v_A)`.

This is an explicit **local radiative boundary approximation**, not the
full MHD characteristic of an arbitrary oblique magnetic field. It supplies
only the FAC/voltage relation; the normal magnetic condition remains
separate. It does not require evolving exterior fluid variables. Responsive
incoming-wave boundary conditions are discussed by
`Wright and Russell (2014) <https://doi.org/10.1002/2014JA019763>`_;
their field-normal model is not a validation of this entire curved-gap
Galerkin construction.

Grazing fields require care. For a centered dipole on a sphere,
:math:`b_n\sim\cos\theta` near the equator. Smooth voltages with nonzero
:math:`\partial_\theta\phi` there have logarithmically divergent boundary
energy. Avoiding a node exactly on the equator does not cure this.
``dipole_boundary_voltage_embedding`` constructs a smooth SH subspace
satisfying :math:`\partial_\theta\phi(\pi/2,\varphi)=0` exactly, using one
independent Fourier constraint per relevant longitude mode. It combines
coefficients instead of deleting all odd-parity voltages: for example,
:math:`\cos^3\theta` is retained. The voltage gauge is excluded explicitly.
Compose scalar evaluation and the gradient with this embedding, and use
its adjoint on the matching current moments.

Finite energy is a **weak-space condition**, not a guarantee of a regular
pointwise current. For example, write :math:`\mu=\cos\theta`, hold v_A
constant and set :math:`V=\mu^2-1/3`. Its energy is finite, but

.. math::

   F_\mu=(1-\mu^2)\Sigma_{A,\theta\theta}\partial_\mu V
        =\frac{\operatorname{sgn}(\mu)(1-\mu^2)
                  \sqrt{1+3\mu^2}}{\mu_0v_A}

has a nonzero jump at the equator. The weak current
:math:`j_r=-\partial_\mu F_\mu/R_M^2` includes that distributional flux
jump. Differentiating the two hemispheres separately and dropping the
interface term would change the boundary law and violate global current
balance. The weak operator includes it without an extra equatorial row.

Conversely, perfectly regular data :math:`j_r=j_0\mu` have the exact
mean-free voltage

.. math::

   V=\frac{\mu_0v_A R_M^2 j_0}{3}\,
     \operatorname{sgn}(\mu)\left(\sqrt{1+3\mu^2}-1\right).

Its surface flux is continuous, but V is not twice differentiable at the
equator. An independent test verifies convergence toward this solution;
it is not appropriate to impose additional smoothness merely to remove
the jump from every individual basis function. This example also has a
finite, discontinuous ideal normal E trace. Finite boundary energy does
not by itself establish a smooth extension into the gap.

Tests distinguish the convergent admissible energy from the divergent
unrestricted case. They do not establish full solution convergence at the
cap/closed-line junction. The chosen local outgoing exterior omits return
propagation between conjugate upper-boundary crossings; it is not a
zero-length transmission model at that junction.

Assembled centered-dipole evolution
-----------------------------------

``DipoleGap`` owns the stationary geometry and precomputed maps. Its state is
:math:`x=(q,\beta)`, where :math:`q=b_r(R_I)` is the **total perturbation**
normal field and :math:`\beta` contains independent connected-segment current
coordinates. Both parts have units tesla. Before the explicit zero-net-current
embedding, the current normalization is

.. math::

   \beta=\frac{\mu_0\mathcal M}{R_I^2}\alpha,
   \qquad \mathbf j=\alpha\mathbf B_0.

``alpha_operator`` returns physical per-segment :math:`\alpha` in
A/(T m²). Closed lines share one alpha; northern and southern open segments
remain independent. Neither beta nor alpha is the older global toroidal
potential. Likewise, q must not be silently stored as the older
``induced_Br`` decomposition.

With ``include_junction_current=True``, the axisymmetric space has one
additional coordinate, :math:`\beta_{\rm sheet}`. The public
``junction_amplitude_operator`` returns it; ``alpha_operator`` still
returns only the regular volume current. The two are not interchangeable.
``dipole_boundary_grid`` supplies quadrature split at the current-patch
footprints on both spheres, including this sheet's footprint.

For longitude-dependent currents, projection follows each flux patch's
intersection with every radial shell. Longitude integration is analytic;
latitude integration uses
Gauss--Legendre quadrature inside each patch. A global point-grid fit of the
discontinuous current is unsuitable here: moving patch edges alias into
radial variation and corrupt the reconstructed field alignment. The
patch-aligned projection removes that error without smoothing the current.
SH and piecewise radial truncation remain explicit approximations.
The radial flux :math:`r^2j_r` uses a local cubic in :math:`1/r`, with
four neighboring edges per cell. Two or three available edges give the
corresponding lower-degree polynomial. Both radial :math:`j_r\propto r^{-2}`
and constant-alpha dipole :math:`j_r\propto r^{-3}` currents are exact even
with one radial cell. Cubic profiles are exact with four or more edges.
The horizontal curl-free current is the derivative of that same flux,
not an independently fitted component. Field evaluation, energy integration
and the current diagnostic share these interpolation weights. The field is
continuous across cell edges; its derivative need not be. This is a local
interpolant, without a smoothing penalty or additional state. General patch
currents still require radial refinement.

``current_field_basis`` can refine the auxiliary volume-current SH
reconstruction without enlarging the evolving normal-field space ``basis``
or changing the connected-current coordinates. The junction's auxiliary
poloidal space contains both this basis and the normal-field ``basis``;
this makes its omitted current tail orthogonal to every retained radial
field. It adds no independent resolution knob.
The outgoing load has its own ``voltage_basis``. Convergence of one of these
spaces does not imply convergence of the others. Angular energy norms are
analytic for the supplied SH normalization. Projection quadrature is raised
to the exact polynomial-product bound on closed regions; cap integrals
remain nonpolynomial and still need an independent quadrature check.
Unresolved magnetic coordinates are rejected at numerical machine rank;
there is no rank truncation, singular-value cutoff in the solution, or
regularization to make such a space invertible.

A single longitude patch instead has an exact axisymmetric reconstruction.
Let :math:`f=R_I\sin^2\theta/r` and, on each hemisphere,

.. math::

   I(f)=\int_0^f\alpha(f')\,df',\qquad
   F=\frac{\mu_0\mathcal M}{R_I}I(f),\qquad
   b_\varphi=\frac{F}{r\sin\theta}
      =\frac{\mu_0\mathcal M\sin\theta}{r^2}\frac{I(f)}{f}.

The integral of the piecewise constant alpha is exact; its polar mean
uses the first patch's value, without a small denominator shift. The
net-current constraint makes the northern and southern integrals agree
on closed lines. This field is divergence-free and has
:math:`\nabla\times\mathbf b=\mu_0\alpha\mathbf B_0` in the weak sense,
without an angular or radial magnetic truncation. It has zero normal
trace at both spheres. No extra state, smoothing or upper-boundary law
is introduced. The radial cells are unused for this special geometry.

Its energy metric is integrated from this same field, with an analytic
radial integral. A hemisphere branch contributes

.. math::

   H[\alpha,\widetilde\alpha]
     =\frac{2\pi\mu_0\mathcal M^2}{R_I}
       \int (c_I-c_{\rm end})\,
          \frac{I(f)\widetilde I(f)}{f^2}\,df,

where :math:`c_I=\sqrt{1-f}` and :math:`c_{\rm end}` is the nonnegative
upper-boundary cosine on caps, or zero at a closed-line apex. Both
hemispheres contribute. Gaussian quadrature uses endpoint cosine rather
than f to resolve the square-root endpoint. Independent finite-difference
curl and direct spherical-volume energy tests verify this representation.
An additional test integrates the ribbon-induction residual against every
retained current mode, including Hall-driven coupling to the radial field.
It passes without reusing the magnetic-energy matrix. Finite current,
normal-field and voltage spaces still leave pointwise Faraday residuals;
exact current reconstruction alone does not remove those projections.

For general longitude-dependent currents, the current-field energy uses
SH orthogonality, not a volume-sized angular evaluation grid. Write the
field coefficients at radius r as
``(b_r, b_cf, b_df)``, multiplying ``Y*rhat``, ``grad_Omega Y`` and
``rhat cross grad_Omega Y`` respectively. Then

.. math::

   \int |\mathbf b|^2\,d\Omega
     = \sum_k \|Y_k\|^2\left[|b_{r,k}|^2
       + n_k(n_k+1)(|b_{cf,k}|^2+|b_{df,k}|^2)\right].

``gap_current_energy_matrix`` integrates this expression radially in each
cell, using the same Green functions as field evaluation. It preserves the
chosen harmonic normalization, current coordinates and all cross terms.
There is no extra projection or regularization. Direct volume quadrature
and an independent analytic radial-current energy test verify the result
on both NumPy and JAX. For the tested degree-10, 24-shell space, the energy
assembly alone changed from about 19 seconds to 15 milliseconds, with a
relative matrix difference of 2.6e-15. This is not a whole-workflow speedup.
Field evaluation also computes each radial Green kernel only once per
distinct evaluation radius, sharing it across all points on that sphere.
The adjoint accumulates those samples before applying the radial kernel.
Neither optimization changes the chosen magnetic space.

Let :math:`z=b_r(R_M)` be the separately prescribed normal trace, and let
:math:`\mathbf b_z[z]` be its potential continuation with zero normal field
at the inner sphere. The complete weak equation is

.. math::

   H\dot x=-K^TS\{R(Kx+K_z z)+E_f\}
           -J^T(Y_A^{-1}Jx+\chi)
           +(D-H_{xz})\dot z,

   (H_{xz})_{kl}=\frac{1}{\mu_0}\int\mathbf b_k\cdot\mathbf b_{z,l}\,dV,
   \qquad (D\dot z)_k=\frac{1}{\mu_0}
       \int_M(\mathbf n\times\mathbf b_k)\cdot\mathbf E_{\rm part}[\dot z]\,dS.

Both terms multiplying :math:`\dot z` are needed. The first is electric
boundary work; the second is the derivative of the prescribed magnetic
continuation. Their q rows cancel, preserving the independent inner
surface-Faraday equation. They do not generally cancel in the current rows.
The total magnetic energy also includes
:math:`x^TH_{xz}z+\tfrac12z^TH_{zz}z`; the corresponding maps are exposed as
``outer_cross_metric`` and ``outer_energy_metric``.

The particular surface E obeys :math:`-\operatorname{curl}_S E_{\rm part}=\dot z`.
For non-axisymmetric changing Br, its rotational part alone can violate
the ideal grazing trace :math:`E_\theta(\pi/2)=0`. An inhomogeneous curl-free
voltage lifting imposes that trace. It is chosen area-orthogonal to all
admissible homogeneous voltage gradients, which remain free unknowns.
This only fixes the decomposition, not an extra smoothing constraint.
It is surface-area orthogonality, **not** orthogonality in the Alfvén
admittance metric. E_part belongs to the prescribed reference; the outgoing
condition applies to its fixed-normal correction, not to every part of the
total E independently. Changing the lifting by :math:`G\lambda` requires
changing both :math:`\phi` and :math:`\chi` by :math:`\lambda`, preserving
:math:`E_t=-G\phi+E_{\rm part}` and :math:`J=Y_A(\phi-\chi)`. A different
lifting with unchanged incoming data would be a different physical drive.
For a full SH normal-field truncation with maximum degree and order N,
the voltage basis needs degree N+1 to represent the highest-order trace.
Pass that basis explicitly as ``voltage_basis``; missing modes are rejected.

The returned evolution maps are named ``state``, ``electric``, ``incoming``,
``outer_normal`` and ``outer_normal_rate``. On a fixed-load interval, E_f
and chi are held while z is linear. ``prepare_gap_evolution`` advances
the ordinary affine system for :math:`(x,z)` using the existing Kompe
integrators; z is prescribed, not a new responding magnetosphere state.
Exponential propagation retains the linear ramp exactly. Split at the
actual input/reference knots, carry x continuously, and do not extrapolate
a history beyond its last sample.

For example, a small manufactured experiment can be explored directly:

.. code-block:: python

   import numpy as np
   from kompe import SHBasis, gauss_legendre_grid
   from kompe.math import pointwise_component_map
   from pynamit.simulation.electrodynamics.dipole_gap import DipoleGap
   from pynamit.simulation.electrodynamics.field_line_induction import (
       dipole_gap_segments,
   )
   from pynamit.simulation.electrodynamics.induction import prepare_gap_evolution
   from pynamit.simulation.electrodynamics.ionospheric_closure import (
       perpendicular_resistance_tensor,
   )

   segments = dipole_gap_segments(
       [0, 0.25, 0.5, 0.75, 1], np.linspace(0, 360, 5),
       inner_radius=6.5e6, outer_radius=13e6, dipole_moment=8e15,
   )
   grid = gauss_legendre_grid(9)
   gap = DipoleGap(
       segments, SHBasis(6, 2), grid, np.linspace(6.5e6, 13e6, 17),
       current_quadrature_order=12, radial_quadrature_order=4,
   )
   theta = np.deg2rad(grid.theta)
   b0 = np.stack((2*np.cos(theta), np.sin(theta), np.zeros_like(theta)))
   b0 /= np.linalg.norm(b0, axis=0)
   resistance = pointwise_component_map(
       perpendicular_resistance_tensor(0.1, 0.03, b0)[1:, 1:]
   )  # Ohms; full perpendicular sheet law, including Hall.
   boundary = gap.boundary_operators(mass_density=1e-18)
   operators = gap.evolution_operators(resistance, boundary)
   E_wind = np.stack((np.zeros(grid.size), 1e-4*np.sin(theta)))
   z0 = np.zeros(gap.basis.coefficient_count)
   z1 = 1e-9 * ((gap.basis.n == 1) & (gap.basis.m == 0))
   duration = 60.0
   advance = prepare_gap_evolution(
       operators, E_wind, np.zeros(operators["incoming"].input_shape), z0,
       outer_Br_rate=(z1-z0)/duration, method="exponential",
   )
   states = np.concatenate(list(advance(np.zeros(gap.state_shape), [0, 30, 60])), axis=-1)
   alpha = gap.alpha_operator(states)  # A/(T m²), including closed lines
   inner_B, prescribed_B = gap.field_operators(grid, gap.inner_radius)
   final_B = inner_B(states[:, -1]) + prescribed_B(z1)  # (r,theta,phi), tesla

This example tests the assembled equations, not MAGE input preparation or
convergence of these deliberately small spatial resolutions.

.. _gap-junction-counterexample:

An analytic open/closed-junction counterexample
-----------------------------------------------

Independent outgoing loads at the two upper crossings are not the limit
of a vanishing exterior connector. This is a continuum issue, not just
under-resolution. Consider a positive dipole moment M, fixed outer Br,
constant v_A, zero incoming voltage, uniform Pedersen resistance eta_P,
zero Hall resistance and no wind. Start from the regular force-free field

.. math::

   \alpha=\alpha_0,\qquad
   \mathbf b=\frac{F(\psi)}{r\sin\theta}\widehat{\varphi},\qquad
   F=\mu_0\alpha_0\psi.

Write :math:`\mathbf E=-\Omega\nabla\psi` in this axisymmetric sector.
At the northern ionospheric footpoint the full sheet law gives

.. math::

   \Omega_{I,N}=\frac{2\eta_P\alpha_0\cos\theta_I}
                       {1+3\cos^2\theta_I},\qquad
   \Omega_{I,S}=-\Omega_{I,N}.

At the outer sphere, :math:`j_r=2\alpha_0M\mu/R_M^3`. Substitution into
the exact scalar-load voltage above gives

.. math::

   \Omega_M=\partial_\psi V
       =-\frac{\mu_0\alpha_0v_A\operatorname{sgn}(\mu)}
                    {\sqrt{1+3\mu^2}}.

The two limiting upper covectors therefore differ even as their geometric
separation vanishes. Here the magnetic perturbation is purely transverse;
the same E satisfies the vector outgoing-wave characteristic. The mismatch
is not caused by a potential magnetic contribution or the scalar reduction.
Let :math:`c_0=\sqrt{1-R_I/R_M}`. The ribbon equation
on each side of the last gap-closed line yields

.. math::

   \dot F_{\rm closed}\ \longrightarrow
      -\frac{2\eta_P\alpha_0M}{R_M^2(1+3c_0^2)},

   \dot F_{\rm cap}\ \longrightarrow
      \dot F_{\rm closed}-\frac{\mu_0\alpha_0M v_A}{R_M^2c_0}.

This is not merely a time-zero mismatch. In this symmetric, Hall-free
torsional sector the limiting equations are local decays. With
:math:`F_c(0)=\mu_0\alpha_0M/R_M`, they give

.. math::

   F_{\rm closed,c}(t)=F_c(0)e^{-\lambda_I t},\qquad
   F_{\rm cap,c}(t)=F_c(0)e^{-(\lambda_I+\lambda_A)t},

   \lambda_I=\frac{2\eta_P}{\mu_0R_M(1+3c_0^2)},\qquad
   \lambda_A=\frac{v_A}{R_Mc_0}.

The finite rate jump means a classical smooth-current continuation cannot
be assumed. Since :math:`\alpha=\partial_\psi F/\mu_0`, evolving this
limiting jump concentrates current on the separating flux surface. A
weak solution with such a sheet is a different regularity claim from a
bounded segment-current solution. More SH modes, finer current patches,
or smoother time integration do not remove the mismatch in the boundary
assumptions. A finite smooth basis can conceal it in a narrowing layer.

The analytic test checks the sign and magnitude of this jump using the
full ionospheric resistance tensor and independently integrated ribbon
geometry. It complements, rather than replaces, the spatial residual
study. This counterexample does **not** by itself invalidate an absorbing
boundary as a weak model. The baseline admits the resulting current sheet;
its physically relevant field and integrated-current observables must be
checked, rather than requiring pointwise FAC convergence at the sheet.
A smooth exterior-connected solution would require a different boundary
response. A taper or extra regularization would silently choose another
model.

Finite fields with an absorbing-boundary current sheet
-------------------------------------------------------

The same axisymmetric, Hall-free example has an exact finite-time solution
throughout the gap. Let :math:`a=R_I`, :math:`R=R_M`,
:math:`\kappa=R/a`, :math:`f=a\psi/M=\sin^2\theta_I`,
:math:`c_I=\sqrt{1-f}` and, on caps, :math:`c_M=\sqrt{1-\kappa f}`.
For constant initial alpha write :math:`F_0=a\beta_0 f`, where
:math:`\beta_0=\mu_0 M\alpha_0/a^2`. With the same homogeneous boundary
data and uniform sheet resistance as above,

.. math::

   F(f,t)=F_0(f)e^{-\lambda(f)t},

   \lambda_{\rm closed}
      =\frac{2\eta_P f}{\mu_0a(4-3f)},\qquad f>a/R,

   \lambda_{\rm cap}
      =\left[\frac{2\eta_Pc_I}{\mu_0(4-3f)}
                  +\frac{v_A}{\sqrt{4-3\kappa f}}\right]
         \frac{c_I+c_M}{a(\kappa-1)},\qquad f<a/R.

The cap expression uses
:math:`c_I-c_M=(\kappa-1)f/(c_I+c_M)` to retain its finite polar limit
:math:`(v_A+\eta_P/\mu_0)/(R-a)` without a small denominator shift.
Independent tests obtain both decay rates from numerical integration of
the geometric ribbon inductance, the full ionospheric sheet tensor and
the vector outgoing characteristic. They also check local magnetic-energy
loss against sheet dissipation and outward Poynting flux.

At the sheet,

.. math::

   K_\theta=-\frac{F}{\mu_0a\sin\theta_I},\qquad K_\varphi=0,
   \qquad
   \mathbf E_I=\frac{\eta_P K_\theta}{1+3\cos^2\theta_I}
       \begin{pmatrix}
          -2\cos\theta_I\sin\theta_I\\
          4\cos^2\theta_I\\
          0
       \end{pmatrix}.

F, K and E remain finite but jump at the separating flux surface.
:math:`\alpha=\partial_\psi F/\mu_0` contains a delta-function current
there. Thus a growing FAC peak under refinement need not imply divergent
magnetic or electric fields. Finite-area FAC remains an observable:

.. math::

   I_{[\theta_1,\theta_2]}=
      \int_{\theta_1}^{\theta_2}j_r\,dS
      =\frac{2\pi}{\mu_0}[F(\theta_2)-F(\theta_1)].

This includes the current sheet; differentiating only the smooth parts
and omitting its jump would give the wrong current. A smoother diagnostic
is :math:`\int j_r\cos\theta\,dS=(2\pi/\mu_0)\int_{-1}^1F\,d\mu`.
In this special Hall-free sector q, the changing radial field, and the
below-sheet perturbation are exactly zero. It therefore cannot establish
accuracy of the general Hall-driven ground magnetic response.

This solution also satisfies Faraday's law **through** the fixed
separating surface, not just on either side. With its normal
:math:`\mathbf n_\Gamma\parallel\nabla\psi`, the jumps obey

.. math::

   \mathbf n_\Gamma\cdot[\mathbf b]=0,\qquad
   \mathbf n_\Gamma\times[\mathbf E]=0,\qquad
   \mathbf K_\Gamma={\mathbf n_\Gamma\times[\mathbf b]\over\mu_0}
      \parallel\mathbf B_0.

There is a delta-function curl of b (the current sheet), but no
delta-function divergence of b or curl of E. Because the interface is
fixed, its changing jump in b is an ordinary piecewise magnetic rate,
not a moving-interface delta function. Both electric traces give
:math:`\mathbf K_\Gamma\cdot\mathbf E=0`: the sheet introduces no
unaccounted work. The regression
``test_absorbing_twist_obeys_integral_faraday_across_the_current_sheet``
uses a loop that crosses this surface. It compares the changing enclosed
flux with electric circulation obtained from the sheet and absorber
laws; it also checks the three jump conditions and the interface work.

There is an elementary existence and uniqueness result in this sector.
The same decay formula holds for any initial torsional profile of finite
magnetic energy, not only constant initial alpha. For equal northern and
southern cap profiles, integrate the energy over both caps and the closed
region:

.. math::

   U={\pi\over\mu_0}\int_0^1 w(f)|F(f)|^2\,df,\qquad
   w(f)={2a\over f^2}
       \begin{cases}c_I-c_M,&f<f_c,\\c_I,&f>f_c.\end{cases}

This weight follows from :math:`dV=d|\psi|\,d\varphi\,ds/B_0`
and :math:`b_\varphi=F/\varpi`; the cap contribution includes its
two disconnected segments. For fixed :math:`0<a<R`, positive eta_P and
nonnegative v_A, lambda is bounded and nonnegative. Multiplication by
:math:`e^{-\lambda t}` consequently gives a unique continuous evolution
in this weighted energy space, and

.. math::

   \|F_1(t)-F_2(t)\|_w\leq\|F_1(0)-F_2(0)\|_w,\qquad
    \dot U=-{2\pi\over\mu_0}\int_0^1 w\lambda|F|^2\,df\leq0.

An independent spherical-volume integral of :math:`b_\varphi^2/(2\mu_0)`
checks this energy weight before and after the jump develops, for three
radius ratios. It includes both disconnected caps, not just one branch.

Thus the jump does not destroy existence, uniqueness or continuous
dependence in the physical norm for this closed analytic subproblem.
It does destroy an assumption of globally smooth FAC. The proof does
not extend merely by assertion to longitude dependence or Hall coupling,
which involve the other magnetic degrees of freedom.

The history diagnostic uses :math:`a=6.5\,\mathrm{Mm}`,
:math:`R=13\,\mathrm{Mm}`, :math:`M=8\times10^{15}\,\mathrm{T\,m^3}`,
:math:`\beta_0=1\,\mathrm{nT}`, :math:`\eta_P=0.1\,\Omega`, and
:math:`v_A=800\,\mathrm{km/s}`:

.. code-block:: bash

   python -m scripts.tools.check_dipole_gap --history \
       --resolution 16 6 24 --resolution 32 12 48 \
       --resolution 64 24 96 --current-order 32

.. list-table:: Area-weighted relative field errors at 60 seconds
   :header-rows: 1

   * - SH degree / flux bins per region
     - K, whole sphere
     - E, whole sphere
     - K, away from junctions
     - E, away from junctions
   * - 16 / 6
     - 19.67%
     - 24.43%
     - 7.33%
     - 9.05%
   * - 32 / 12
     - 13.85%
     - 17.32%
     - 2.57%
     - 3.23%
   * - 64 / 24
     - 9.84%
     - 12.34%
     - 0.328%
     - 0.421%

The independent output quadrature breaks exactly at both junctions;
``away`` excludes a fixed 3-degree band on either side of each one.
Assembly quadrature resolves current-patch footprints at both radii.
The current field and energy now use the exact axisymmetric representation
above, so the radial-cell count does not affect these results. These
numbers replace the earlier SH-smoothed-current benchmark, not merely
its error thresholds. Errors include all physical components, including
radial E. At the finest resolution the cosine-weighted FAC error is
0.571%, while total FAC in a narrow northern 43--47 degree colatitude
band still has 3.69% error.
The growing sampled FAC peak is not a physical layer-width prediction.
The trend supports convergence of finite fields for this particular weak
model; even the finest global field errors are not negligible. Neither
negligible junction influence nor convergence of general Hall/non-axisymmetric
or native MAGE response has been established.

.. _gap-weak-wellposedness:

What energy and the Hall term establish in general
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For exact admissible magnetic fields, define the boundary-work form

.. math::

   a(\mathbf v,\mathbf b)
      =\int_I\mathbf K_v\cdot R\mathbf K_b\,dS
       +\int_M\mathbf g_v\cdot Z\mathbf g_b\,dS,\qquad
   \mathbf g=-\mathbf n\times\mathbf b/\mu_0.

The magnetic energy includes the gap and the potential field below the
sheet. Here K is a three-vector with zero radial component.
With :math:`P_\perp=I-\widehat{\mathbf B}_0\widehat{\mathbf B}_0^T`,
the sheet part obeys

.. math::

   D_I(\mathbf b)=\int_I\eta_P|P_\perp\mathbf K_b|^2\,dS,\qquad
   |a_H(\mathbf v,\mathbf b)|
       \leq C_H\sqrt{D_I(\mathbf v)D_I(\mathbf b)},\qquad
   C_H=\mathop{\rm ess\,sup}_I |\eta_H|/\eta_P.

This follows because the cross product with the unit field acts only
on the perpendicular currents and preserves their lengths. It assumes
positive eta_P and finite C_H. Hall self-work is zero; Hall coupling
is bounded in the dissipative norm. No inverse of the horizontal
resistance tensor is needed, even where Br is zero. The regression
``test_hall_work_is_bounded_by_pedersen_work_even_at_grazing`` attains
this bound for two horizontal current directions at radial components
including zero and +/-1e-12. The tensor implementation sums squared
components on its Pedersen diagonal; subtracting a component squared
from one would lose these small physical terms by cancellation.

Together with the positive-semidefinite upper impedance, this gives
:math:`\dot U=-D_I-D_M\leq0` for a solution with legitimate traces and
the stated interface conditions. Applied to the difference of two
solutions with the same prescribed data, it proves magnetic uniqueness
and continuous dependence **within that solution class**. It does not
prove that a solution in that class exists.

For the **weak magnetic problem**, a more specific existence argument
is possible under explicit hypotheses. Take a smooth, solenoidal, nonzero,
fixed B0 in the spherical gap; assume its grazing sets on the two spheres
have zero surface area. Let eta_P and v_A be fixed, continuous and
strictly positive, and C_H finite. Start with smooth compatible magnetic
fields: solenoidal throughout, potential below the sheet, and with curl
parallel to B0 in the gap. Let H be their closure in magnetic energy,
and define weighted traces on this initial domain by

.. math::

   T_I\mathbf b=\sqrt{\eta_P}P_\perp\mathbf K_b,\qquad
   T_M\mathbf b=Z^{1/2}\mathbf g_b.

These traces are closable, rather than extra independent boundary states.
To see why, suppose :math:`\mathbf b_k\to0` in H and both weighted
traces converge in surface L2. On a boundary patch away from grazing,
any smooth tangential test electric field can be extended ideally into
the gap, with support near that patch. At the inner sheet extend it below
with the same tangential trace. Green's identity then gives, for the
respective boundary,

.. math::

   \int_I\mathbf K_{b_k}\cdot\mathbf E_t\,dS
       ={1\over\mu_0}\int\mathbf b_k\cdot\nabla\times\mathbf E\,dV
       \longrightarrow0,

   \int_M\mathbf g_{b_k}\cdot\mathbf E_t\,dS
       ={1\over\mu_0}\int\mathbf b_k\cdot\nabla\times\mathbf E\,dV
       \longrightarrow0.

The volume current does no work against these ideal tests. The weighted
trace maps are locally invertible on tangential currents away from
grazing, so their putative limits vanish there. An L2 limit cannot remain
supported on a zero-area grazing set. Thus completing the graph norm
:math:`\|\mathbf b\|_H^2+t_* (D_I+D_M)` keeps an injective embedding into H:
one cannot acquire a nonzero dissipative trace for a zero magnetic field.
Here :math:`t_*>0` is any fixed time unit converting power to energy in
the norm, not a parameter of the evolution; all such norms are equivalent.
The Hall bound makes the resulting boundary-work form continuous on this
domain. Adding a positive resolvent term
:math:`\lambda(\mathbf v,\mathbf b)_H` makes it coercive. Lax--Milgram
then gives the resolvent range condition; accretivity gives the unique
unforced, contractive magnetic evolution in this energy completion. See
`Arendt and ter Elst, sections 3--4
<https://arxiv.org/html/1104.1013v1#S4>`_. This argument concerns the exact
force-free space, not the finite ``H+C`` reconstruction. It introduces
no physical damping, cutoff, smoothing scale or boundary state.

There is also a useful positive-time conclusion. The real boundary
form obeys

.. math::

   |a(v,b)-a(b,v)|\leq
   2C_H\sqrt{D_I(v)D_I(b)}
   \leq C_H\{a(v,v)+a(b,b)\}.

Thus its complexification is sectorial, with
:math:`|\operatorname{Im}a(b,b)|\leq C_H\operatorname{Re}a(b,b)`.
Under the trace and density hypotheses just stated, the magnetic
semigroup is analytic, not just contractive; this is an application
of `Arendt and ter Elst, Theorem 6.4
<https://arxiv.org/html/1104.1013v1#S6>`_. In particular its homogeneous
evolution has an energy-space time derivative for every positive time,
even when the initial state is outside the generator domain. This does
not require the initial derivative to exist or converge pointwise.
The Hall/Pedersen regression now also checks the sector bound with a
complex current polarization that attains equality, including grazing.

The conclusion extends to a fixed admissible boundary forcing
:math:`F\in V'` during each held interval. Write the positive generator
as A, so the evolution is :math:`\dot b+Ab=F`, and let
:math:`\ell=(A+\lambda)^{-1}F\in V` for any positive inverse-time
constant lambda. With :math:`T(t)=\exp(-tA)`, the variational solution is

.. math::

   b(t)=\ell+T(t)(b_0-\ell)
            +\lambda\int_0^t T(s)\ell\,ds,
   \qquad
   \dot b(t)=-A T(t)(b_0-\ell)+\lambda T(t)\ell.

Analyticity makes this derivative finite in magnetic energy at positive
time. Lambda is only part of this resolvent argument, not a load,
regularizer or parameter added to the model. Finite pointwise traces or
a complete singular ideal-E reconstruction do not follow from this
energy-space statement alone. It explains why an abrupt switch can be
consistent with continuous B and an unresolved initial derivative;
it does not excuse a persistent positive-time Faraday or interface error.

The local planar Hall-step benchmark makes this distinction explicit.
After normalizing time and amplitude, its odd Fourier modes satisfy
:math:`\dot q_n+nq_n=1`, with :math:`q_n(0)=0`, and their potential
magnetic energy metric is proportional to 1/n. Therefore

.. math::

   q_n(t)={1-e^{-nt}\over n},\qquad
   \|\dot q(t)\|_H^2
      =\sum_{n=1,3,5,\ldots}{e^{-2nt}\over n}
      =\operatorname{atanh}(e^{-2t}),\quad t>0.

The last norm diverges as t approaches zero, whereas
:math:`\|q(t)\|_H^2=O(t^2\log(1/t))` tends to zero. To bound the
infinite sum, use :math:`|q_n|\leq\min(t,1/n)`, split at ceil(1/t),
and bound the harmonic sum and cubic tail by integrals. Even including
the unused even modes gives
:math:`\|q(t)\|_H^2\leq t^2[3/2+\log\lceil1/t\rceil]`.
This is a continuous magnetic state without an initial derivative in
magnetic energy norm. It does **not** mean that the scalar energy
derivative diverges: in this example :math:`U'(0)=0`.
``test_hall_step_is_continuous_but_has_no_initial_energy_space_derivative``
checks the independently summed positive-time rate and exact diagonal
exponential on NumPy and JAX. It demonstrates a consistent initial layer
in this analytic example, not convergence of the native dipole layer.

Prescribed driving must also define finite work in this domain. For
example, the upper electric drive must have finite squared integral
weighted by the reciprocal nonzero impedance eigenvalues. Near grazing
this includes :math:`|E_{{\rm drive},\parallel t}|^2/|\widehat B_{0n}|`.
A generic nonzero constant in that component need not be admissible.
A smooth finite three-component ideal E has a tangential component
along the field of order :math:`\widehat B_{0n}`, and passes this check;
an arbitrary tangential input must not be assumed to do so.

There is a separate **Faraday equivalence** question. For regular fields
one can expose it without postulating a new electric state:

* Solenoidality permits a particular :math:`\mathbf E_*` with
  :math:`\nabla\times\mathbf E_*=-\dot{\mathbf b}`. Potential magnetic
  test fields in the full weak space impose normal Faraday at both
  spheres. Therefore :math:`\mathbf E_{*,t}-\mathbf E_{\rm load,t}` is
  a surface gradient on each whole sphere, defining boundary values of
  a scalar Phi up to constants.
* Set :math:`\mathbf E=\mathbf E_*-\nabla\Phi` and transport Phi using
  :math:`\mathbf B_0\cdot\nabla\Phi=\mathbf B_0\cdot\mathbf E_*`.
  This preserves Faraday and imposes ideality. Exact zero-normal,
  field-aligned-current tests pair with its endpoint mismatch
  :math:`\Phi_+-\Phi_- -\int_-^+\mathbf E_*\cdot d\mathbf x`.
  Arbitrary compatible current tests eliminate that mismatch, apart
  from the boundary-potential constants. The whole-sphere gradients,
  not a punctured label chart alone, exclude untested circulations.

This explains the role of both normal-field and connected-current
degrees of freedom. It requires sufficient test spaces, all connected
segments, and no closed field lines wholly inside the gap. Extending
this reconstruction to every singular field in the energy completion,
with the appropriate ideal E and junction traces, still requires a
regularity argument. The explicit torsional solution verifies that
extension for its sheet, not for arbitrary Hall-coupled histories.
Consequently the weak magnetic existence argument, local mapping
identities, and numerical convergence must not be presented as one
interchangeable validation. The general native closure remains unverified.

.. _gap-distributional-transport:

What ribbon transport establishes across a separating sheet
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

There is a more precise reduction of the Faraday check, without assuming
that every weak magnetic solution already has a suitable E. On a smooth
field-line chart :math:`(q^1,q^2,s)`, let beta be the magnetic flux two-form
and epsilon the electric one-form. For a finite time window define

.. math::

   F=\Delta\beta+d\mathcal E,\qquad
   \mathcal E=\int\epsilon\,dt,\qquad
   \mathcal E_s=0.

Assume these fields are distributions with the stated boundary traces;
locally integrable fields with finite piecewise traces are one sufficient
case. Magnetic solenoidality gives :math:`dF=0`. The two ribbon equations
set :math:`F_{s1}=F_{s2}=0`. Consequently

.. math::

   F=f(q^1,q^2,s)\,dq^1\wedge dq^2,\qquad
   \partial_s f=0.

Thus the **complete distributional seed residual**, not just its smooth
off-interface part, determines F along the chart. The coordinate-free
identity is :math:`\mathcal L_{B_0}F=d(\iota_{B_0}F)+\iota_{B_0}dF=0`;
this uses `Cartan's formula, Proposition 1.31 in Calegari's notes
<https://math.uchicago.edu/~dannyc/courses/differential_topology_2016/differential_forms_notes.pdf>`_.
The coordinate argument extends to distributions because its derivatives
are linear and commute, and its coordinate changes are smooth. It does
not multiply two singular fields or evaluate a delta at a point.

For example, an added electric integral
:math:`J(q^2)H(q^1)\,dq^2`, independent of s, satisfies the same ribbon
equations but contributes
:math:`J(q^2)\delta(q^1)\,dq^1\wedge dq^2` to F. Every off-interface
Faraday probe misses it. The symbolic regression
``test_ribbon_transport_retains_a_distributional_seed_defect`` retains
this term in a nonzero, solenoidal manufactured magnetic change.
Across a field-aligned interface, both one-sided ideal fields obey
:math:`[E]\cdot B_0=0`; hence its curl delta
:math:`n_\Sigma\times[E]` is parallel to B0, consistently with the
transported defect. Mapping does not remove that source.

If every connected segment is covered by such charts, starts on a
transverse seed surface, and the full seed residual vanishes, the ribbon
construction satisfies distributional Faraday throughout those charts.
The independent endpoint check must still verify the other load law.
This is a **conditional reconstruction statement**, not an existence
theorem for all fields in the magnetic energy completion: trace existence,
integrability of the reconstructed E near grazing, and compatibility
between charts still need justification for that larger class. Nor can
a finite set of passing seed tests establish that the entire seed
distribution is zero. It identifies what the numerical audits need to
control without adding an exterior state or changing Faraday's law.

Why not impose an algebraic junction match?
-------------------------------------------

An instantaneous connection of the two exterior crossings is possible as
a different, spatially coupled boundary operator, without adding an
exterior dynamical state. It transmits an outgoing signal from one crossing
back into the other. That is not independent absorption. Applying it to
every cap line would assert instantaneous conjugate communication through
the whole excluded magnetosphere.

Matching just the voltage at the upper equator does not fix the problem:
the analytic counterexample already has a continuous voltage; its mapped
electric-field covectors have different limits. Replacing v_A by its normal
component also changes the shear load, whose obliquity factors are already
included. Neither is an innocuous numerical correction.

A transition between transmission and absorption needs an explicit
physical choice about exterior return, propagation or attenuation. Geometry
alone does not specify a unique transition. No such law is inferred here.
The simple absorber therefore remains the baseline, with its current-sheet
limit made explicit, rather than gaining a speculative matching operator.

Current-bearing spatial diagnostic
-----------------------------------

``scripts/tools/check_dipole_gap.py`` checks both ribbon covectors directly
from the assembled rate and endpoint electric fields. Its manufactured
state has bounded segment currents, a non-axisymmetric inner normal field,
Hall resistance, zero incoming drive and fixed outer Br. No native inputs
enter this check. By default it evaluates the initial instantaneous rate;
``--time`` first evolves the same manufactured state with the exponential
integrator. For example:

.. code-block:: bash

   python -m scripts.tools.check_dipole_gap --resolution 40 12 64 \
       --time 20 --ribbon-order 256 --current-order 48 --residual-order 12

Each component is normalized separately by its endpoint-covector norm;
psi and phi have different units. The diagnostic also prints the signal
magnitudes, so a small denominator is visible. These are unweighted
centerline residuals, not area-weighted field errors or errors in magnetic
energy. They do not separate all spatial-projection errors from the
junction effect. Together with the independent analytic counterexample,
they rule out interpreting the small potential-only ribbon test or exact
energy balance as general validation of the current-bearing gap.

The same diagnostic now independently checks
:math:`\nabla\times\mathbf b/\mu_0-\alpha\mathbf B_0` and the
reconstructed current perpendicular to B0 on three interior spheres.
Angular quadrature stays within the declared current patches; the curl
uses the reconstructed radial-flux derivative, not magnetic-energy work.
Both the state and its rate are checked, with RMS magnitudes reported
alongside relative errors. A constant-alpha analytic curl verifies this
diagnostic independently.
For general currents it separates angular SH projection loss from radial
reconstruction error. The former is reported as a **signed squared**
fraction :math:`1-\|P_{SH}j\|^2/\|j\|^2`; a negative value signals
insufficient diagnostic quadrature rather than being silently clipped.
The latter compares reconstructed current coefficients with independent
full-vector current moments at the evaluation radius. In the exact
axisymmetric case, the diagnostic instead finite-differences the magnetic
field itself; typical relative curl/current residuals are around ``1e-10``.

It also checks :math:`\dot q+\operatorname{curl}_S\mathbf E_I`
by fourth-order finite differences of the unprojected sheet electric field
on a separate grid. It does not reuse the model's Helmholtz analysis.
The step is halved from ``1e-4`` to ``5e-5`` radians to isolate derivative
error. Independent poloidal and constant-alpha Hall examples verify both
a resolved curl and a deliberately unresolved projection remainder.
The output retains absolute RMS values of the residual, electric curl
and Br rate, all in T/s. A large relative residual after near-cancellation
must not be confused with a large absolute induction rate.

With inverse-radius interpolation, the evolved non-axisymmetric example
above still has a **38.54%** closed-line psi ribbon residual and a
**1.108%** sheet-Faraday residual. The latter is
:math:`1.277\times10^{-13}\,\mathrm{T/s}` against an electric-curl RMS of
:math:`1.153\times10^{-11}\,\mathrm{T/s}`. Halving the derivative step
changes the relative residual by less than ``1e-12``. The current errors
for the state are:

.. list-table:: Reconstructed current at 20 seconds
   :header-rows: 1

   * - :math:`(r-R_I)/(R_M-R_I)`
     - Total current RMS error
     - Angular unresolved RMS
     - Radial reconstruction RMS error
   * - 0.15
     - 70.46%
     - 70.46%
     - 0.721%
   * - 0.45
     - 49.34%
     - 49.12%
     - 4.70%
   * - 0.80
     - 32.16%
     - 31.01%
     - 8.51%

All columns use the segment current's RMS as denominator; angular RMS
is the square root of the diagnostic's squared fraction. The dominant
error here is angular, not radial interpolation. The simple radial fix
preserves two exact limits but does **not** solve the general consistency
problem.

These results do not support calling the general current-bearing space
converged. In particular, adding current coordinates without enough
magnetic resolution can worsen the local approximation, even when the
energy matrix is invertible. Evolving junction current sheets also
require weak, integrated-current comparisons; strong current norms alone
are not appropriate certificates of their limiting behavior.

A separate, higher-degree magnetic reconstruction was also tested while
holding the normal-field state fixed. It exposed more unresolved sheet
induction instead of resolving the mismatch. That extra basis option was
removed: independently multiplying resolution knobs is not a substitute
for a compatible spatial space. The exact axisymmetric path establishes
one such space, not a justification for the general SH approximation.

These checks did not identify a sign error, and adding damping would not
establish consistency. The remaining task is convergence of a compatible
magnetic representation and of the physical observables. The later
interior-E reconstruction below tests all three volume components of
Faraday at off-grid probes. It distinguishes a transported sheet residual
from an integration error; it does not make either endpoint condition or
the pointwise sheet equation exact in a finite space.

Interpreting the pointwise residuals
------------------------------------

The aggregate percentage above is not a percentage error in the magnetic
or electric field. A subsequent controlled audit separated its m=0 and
m=1 sectors, which evolve independently for the stated axisymmetric
background, uniform resistances and boundary load. The m=0 sector starts
from constant alpha and zero q; the m=1 sector retains the longitude-varying
current and both real degree-2/order-1 q coefficients from the manufactured
example. The exterior model and its parameters are unchanged.

Two independent checks rule out several simpler explanations:

* With :math:`f=R_I\sin^2\theta/r`, the electrostatic potential
  :math:`\Phi=Vf\cos(2\varphi)` gives both :math:`E\cdot B_0=0` and
  :math:`\nabla\times E=0`. Prescribing its sheet E and upper voltage
  must not induce a magnetic field from zero initial current. The
  assembled forcing terms cancel to about ``1e-13`` relative precision.
* Smooth non-axisymmetric currents
  :math:`\alpha\propto f^{m/2}\cos(m\varphi)`, for m=1,2, have independently
  derived magnetic fields. Start from :math:`F\nabla\varphi`, add a gradient to remove
  divergence, and add harmonic potential images to impose both normal
  traces. SymPy verifies their curl, divergence and normal traces exactly.
  Numerical reconstruction then has second-order radial convergence,
  rather than an unexplained sign or normalization discrepancy.

The audit also checked weak Faraday against exact, zero-normal-trace test
fields with currents proportional to
:math:`\sqrt f P_j(2f-1)\cos\varphi` and
:math:`\sqrt f P_j(2f-1)\sin\varphi`, for j=0,...,4. Here P_j is the
ordinary Legendre polynomial. These checks independently integrate
:math:`\int v\cdot\dot b\,dV/\mu_0` and the sheet/upper electric work;
they do not use the assembled energy matrix as the expected answer.
The maximum below is over those ten matching-m=1 tests, each normalized
by its own boundary-work magnitude, not by the largest signal.

.. list-table:: m=1 sector at 20 seconds, with matched refinement
   :header-rows: 1

   * - SH degree / flux bins per region / radial cells
     - Closed-line pointwise psi residual
     - Largest tested weak-Faraday residual
     - K change from previous resolution
   * - 16 / 3 / 32
     - 45.5%
     - 12.2%
     - --
   * - 32 / 6 / 64
     - 42.2%
     - 0.659%
     - 0.886%
   * - 64 / 12 / 128
     - 34.5%
     - 0.0741%
     - 0.536%

K changes use a separate, fixed area-weighted output quadrature. On the
last refinement the full three-component E changes by 0.485% and inner
Br by 0.142%. These are successive-resolution differences, not absolute
errors against an exact solution. Five longitude sectors and SH order 2
are held fixed in this table. A separate 5/9/13-sector study, increasing
SH order to 2/4/6, reduces the K change from 0.497% to 0.118% while leaving
the closed-line pointwise psi residual essentially unchanged. Increasing
longitude resolution is not the main remedy for this example.

The axisymmetric sector is less resolved: the last matched refinement
still changes K by 6.27%, E by 8.61% and inner Br by 9.82%. Furthermore,
even the exact axisymmetric current-field representation has a roughly
52% pointwise psi residual with six flux bins per region, while satisfying
its retained, integrated ribbon equations. This demonstrates why a large
pointwise percentage alone cannot diagnose a failure of the boundary law.
It does not excuse that percentage or certify arbitrary forcing: current
space refinement, physical observables and independent weak tests all
remain necessary. Ten smooth test fields are not a complete norm of the
volume residual.

Incorporated axisymmetric junction current
------------------------------------------

The Hall-free analytic solution above has a genuine jump in F at
:math:`f_c=R_I/R_M`. Piecewise constant volume alpha makes F continuous,
so it can only approximate that jump with a narrowing layer.
``DipoleGap(..., include_junction_current=True)`` adds one axisymmetric
magnetic mode,

.. math::

   F_{\rm sheet}=R_I\beta_{\rm sheet}H(f-f_c),\qquad
   b_{\varphi,\rm sheet}=\frac{F_{\rm sheet}}{r\sin\theta}.

Here H is the Heaviside step and :math:`\beta_{\rm sheet}` has units
tesla. The resulting current is a field-aligned sheet on the separating
flux surface. It is divergence-free, has zero normal field at both spheres,
and has zero upper tangential trace almost everywhere. Its finite magnetic
energy and cross terms with the existing current modes are integrated
directly. This adds a gap-current coordinate, not an exterior dynamical
state, a new boundary condition, damping or regularization.

The field, energy cross terms, sheet Ohm law, Hall footprint, prescribed
outer-normal forcing and time integrator all use this one state coordinate.
There is no separate sheet-evolution implementation. The scalar upper load
does no direct work on the pure sheet mode; coupling to the other magnetic
coordinates still enters through the full energy metric and ionospheric law.
The cap trace is chosen at the exact jump; away from it the field has no
artificial width. A split quadrature is required to integrate its traces.

Independent checks cover its Ampere jump, closed energy integrals, mixed
volume-energy integrals, Hall delta sources and the integrated ribbon
equation against every retained current mode. NumPy/JAX tests advance and
restart the enriched state with the existing ``prepare_gap_evolution``.
For example, with :math:`c=\sqrt{1-R_I/R_M}`, its unit-amplitude metric is

.. math::

   H_{\rm sheet,sheet}=\frac{4\pi R_I^3}{\mu_0}
     \left[\frac{c}{1-c^2}-\operatorname{atanh}c\right].

``scripts/tools/check_junction_sheet.py`` now uses this library assembly
directly. With the **same Hall-free benchmark and boundary load**, it gives
these whole-sphere, area-weighted errors at 60 seconds:

.. list-table:: Original and enriched axisymmetric magnetic spaces
   :header-rows: 1

   * - SH degree / flux bins per region
     - K: original / enriched
     - E: original / enriched
   * - 16 / 6
     - 19.67% / 0.290%
     - 24.43% / 0.203%
   * - 32 / 12
     - 13.85% / 0.0894%
     - 17.32% / 0.0933%
   * - 64 / 24
     - 9.84% / 0.0616%
     - 12.34% / 0.0803%

At degree 32, the largest enriched-space errors over 5, 20 and 60 seconds are
0.287% for K and 0.416% for E. These runs use assembly order 48 and
independent output order 256 per split interval. The sheet amplitude itself is less accurate
at early times; good integrated field accuracy must not be interpreted as
exact pointwise trace accuracy.

This is an incorporated current-space improvement, **not** a validated
replacement for the full curved model or a dipole ``Simulation`` option.
The next section checks its axisymmetric Hall response. The incorporated
longitude-dependent construction is described in
:ref:`gap-harmonic-junction`; this axisymmetric benchmark does not validate
it. In particular, :math:`F(\psi,\varphi)\nabla\varphi` alone is not
divergence-free. Nonzero longitude modes require the magnetic divergence
correction and its coupled energy, not independent copies of the
axisymmetric formula. Their source quadrature, boundary images and
current-field cross energy require their own convergence checks.

Hall response at the sheet footprint
-------------------------------------

The next check does not simply switch Hall on in the isolated torsional
formula. It retains the evolving q field, its potential continuation on
both sides of the ionosphere, and its feedback on the torsional current.
It uses the incorporated ``DipoleGap`` mode, but does not establish a
general curved ``Simulation`` workflow.

At a fixed flux surface, distributional Maxwell equations require

.. math::

   n\cdot[b]=0,\qquad n\times[b]=\mu_0K_{\rm gap},\qquad
   n\times[E]=0.

Brackets denote increasing-flux jumps and n is the surface normal.
The axisymmetric twist satisfies the magnetic conditions with a
field-aligned gap sheet current. Its Hall-free electric jump is normal
to that surface. At the ionospheric footprint, however, Hall gives

.. math::

   [E_\varphi]=\eta_P[K_\varphi]
                   -\eta_H\widehat B_{0r}[K_\theta].

Keeping only the torsional jump would violate tangential E continuity.
An induced azimuthal sheet-current jump can instead cancel it. This
relation must follow from induction; it is not an independently imposed
matching law.

An independent local example establishes the mechanism. Use a periodic
flat ionosphere with physical coordinate x of period :math:`2\pi L`,
uniform coefficients, potential magnetic fields in both half-spaces,
and prescribed :math:`K_x=A H(\sin(x/L))`. This prescribes the cross-junction
current to isolate its magnetic response; it is not a complete gap model.
For :math:`q_n\cos(nx/L)`, Ampere gives
:math:`K_y=2q_n\sin(nx/L)/\mu_0`, and Faraday gives

.. math::

   \dot q_n+{2\eta_P n\over\mu_0L}q_n
      ={2\eta_H\widehat B_{0r}A\over\pi L},\qquad n\ \text{odd},

with zero forcing for even n. Starting from q=0,

.. math::

   q_n(t)={\mu_0\eta_H\widehat B_{0r}A\over\pi\eta_P n}
          \left(1-e^{-2\eta_Pnt/(\mu_0L)}\right),\qquad n\ \text{odd}.

The energy metric per unit length along the footprint is
:math:`H_n=2\pi L^2/(\mu_0n)`. Thus the 1/n tail has finite magnetic
energy, but its sum has a logarithmic Br singularity at the footprint.
The induced K_y cancels the Hall jump, leaving a continuous E_y for
positive time. Exact summation and symbolic differentiation check this
statement; a separate NumPy/JAX test recovers the modal rates and forcing
through the production magnetic-work factory. The two opposite periodic
jumps also retain zero net normal flux.

In the dipole test the q block has the independent Pedersen rates

.. math::

   \gamma_n={\eta_P(2n+1)\over
       \mu_0a[1-(a/R)^{2n+1}]}.

The Hall forcing from the incorporated junction mode includes both the smooth
curl inside the closed band and delta functions at its two edges. The
new test integrates them separately, including their exact cancellation
in n=0, and compares with the assembled q rate. Differentiating only
between the junctions would omit the principal singular source.

For the northern footprint :math:`\theta_c=\arcsin\sqrt{a/R}`, the local
large-n prediction is

.. math::

   B_r(\theta,t)\sim C(t)\log|\theta-\theta_c|+O(1),\qquad
   C(t)={\eta_H\widehat B_{0r,c}\,\beta_{\rm sheet}(t)
             \over2\pi\eta_P\sin\theta_c}.

Consequently a degree-N reconstruction at the footprint grows as
:math:`-C\log N`, not towards a bounded point value. With etaP=0.1 ohm
and etaH=0.03 ohm, the measured change from degree 128 to 256 at 20 s is
``-1.5864e-11 T``; the independent coefficient predicts
``-1.5951e-11 T``. At 60 s the corresponding values are
``-1.5048e-11 T`` and ``-1.5367e-11 T``. This agreement supports the
singularity interpretation; it is not evidence of pointwise convergence.

.. list-table:: Hall refinement, 48 flux bins per region, at 60 seconds
   :header-rows: 1

   * - SH degree
     - Br change from previous
     - K change from previous
     - E change from previous
   * - 64
     - --
     - --
     - --
   * - 128
     - 7.72%
     - 1.80%
     - 2.42%
   * - 256
     - 5.51%
     - 1.28%
     - 1.73%

These are whole-sphere, area-weighted successive-resolution changes, not
errors against an exact dipole trajectory. The current-patch count is
fixed here to isolate SH refinement. The Br norm converges slowly because
of the logarithmic footprint. Joint refinement from degree 64 / 24 flux
bins to degree 128 / 48 flux bins changes K by 1.79% with the enrichment,
versus 7.41% in the original space; E changes by 2.42% versus 8.99%.
These improvements still do not give an absolute-error estimate.
Increasing Hall resistance to 0.3 ohm at
etaP=0.1 ohm remains substantially less resolved: with 24 flux bins per
region, changing degree 64 to 128 changes K and E at 60 s by about 24% and
22%. The solution is strongly decayed by then, but the relative changes
must not be hidden by its small amplitude. The enrichment is not a
general, tolerance-controlled Hall solver.

Reproduce the diagnostic, refining quadrature as well as the spaces:

.. code-block:: bash

   python -m scripts.tools.check_junction_sheet --etaH 0
   python -m scripts.tools.check_junction_sheet \
       --resolution 64 48 --resolution 128 48 --resolution 256 48

**Interpretation:** this supports a finite-energy Hall response to the
idealized sheet, but not bounded pointwise magnetic fields. The sheet and
its logarithmic footprint arise at the last field line contained within
the computational sphere, not necessarily at a physical open/closed-field
boundary. Enriching the magnetic basis represents this chosen absorber
more faithfully; it does not remove that model dependence. No taper,
finite layer width, extra resistivity, or exterior transmission law has
been introduced to make the peak finite. Converged interior Faraday,
strong-Hall convergence, and verification of the implemented
longitude-dependent construction with its coupled interface checks remain prerequisites for enabling
general curved ``Simulation`` evolution.

Cap-current cusps are a different normal-trace problem
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The connected cap basis permits :math:`\alpha\sim1/u` at grazing,
where u is the upper-footpoint cosine. This is an integrable volume
current, distinct from the separate delta-current sheet. Its magnetic
field is continuous but has a square-root cusp at the ionospheric
footprint. The native attribution in
:ref:`gap-common-energy-quadrature` makes this contribution important.

Let :math:`s=\sin\theta_c=\sqrt{a/R}`, :math:`c=\cos\theta_c`, and
:math:`\sigma=+1,-1` for the northern and southern footprints. With
:math:`x=a(\theta-\theta_h)` increasing along :math:`\hat\theta` and
:math:`\epsilon=-\sigma`, the cap occupies :math:`\epsilon x>0`.
Define its endpoint amplitude directly from the existing current
coordinates:

.. math::

   B_h(\varphi)=\sum_m s^{|m|}\Phi_m(\varphi)
       \sum_k(-1)^k\sqrt{2k+|m|+1}\,\beta^{\rm raw}_{h,m,k},\qquad
   \beta^{\rm raw}=\mathrm{embedding}\,\beta.

Here :math:`\Phi_m` is the declared real Fourier phase and
:math:`P_k^{(|m|,0)}(-1)=(-1)^k`; the square root is the canonical
polynomial normalization. Radial Ampere gives the leading local terms

.. math::

   u\sim\sqrt{\kappa\epsilon x},\qquad
   \kappa=\frac{2c}{as},\qquad
   b_\varphi=b_{\varphi,c}-2sB_hu+O(u^2),\qquad
   K_{\theta,\rm cusp}=\frac{2s}{\mu_0}B_hu.

The leading potential continuation on both sides of the sheet obeys
:math:`K_\varphi=2\mathcal H_x[q]/\mu_0`. Here
:math:`\mathcal H_x f=\pi^{-1}\operatorname{pv}\int f(t)/(x-t)\,dt`,
so its multiplier on :math:`e^{ikx}` is :math:`-i\,\mathrm{sgn}(k)`.
This states the sign explicitly: the
`DLMF definition <https://dlmf.nist.gov/1.14.E41>`_ instead uses t-x
in the denominator.
For smooth positive Pedersen resistance, local Faraday therefore gives

.. math::

   \dot q+\frac{2\eta_P}{\mu_0}|D_x|q
       =\eta_H\widehat B_{0r,h}\,\partial_xK_{\theta,\rm cusp}.

At fixed positive time, sufficiently regular amplitude histories have
the leading high-wavenumber response

.. math::

   q_{\rm cusp}=-\epsilon\frac{\eta_H\widehat B_{0r,h}}{\eta_P}
        sB_h\sqrt\kappa\sqrt{(-\epsilon x)_+}.

Thus the leading normal-field square root lies on the **closed side**.
It is not another logarithmic junction trace. More importantly, this
is a dynamic asymptotic, not an additional algebraic matching condition:
a square-root electric cusp is already continuous. The normal modal
coefficients decay as :math:`|k|^{-3/2}`; amplitude-rate/history terms
enter at :math:`|k|^{-5/2}`. An enriched decomposition
:math:`q=Q B_h+r` must retain :math:`-Q\dot B_h` in the remainder's
evolution, and :math:`-\dot Q B_h` if the load changes Q. Arbitrary
initial normal fields cannot be silently replaced by the asymptotic
trace. Scaling both conductances by the same factor leaves
:math:`\eta_H/\eta_P` fixed in the present native experiment, but does
not remove the amplitude-rate term.

Independent symbolic tests check the dipole endpoint expansion, the
opposite-side Hilbert sign, and a time-dependent modal example. They do
not establish a global enriched basis. Such a basis must preserve
independent hemispheric amplitudes, zero net normal flux, one harmonic
continuation, all cross energies and the full induction pairing.
The next endpoint term can also produce :math:`x\log|x|`; the separate
junction sheet retains its logarithmic trace. No static cusp correction,
physical smoothing width or extra boundary law is implemented from this
local argument alone.

Dynamic cusp validation uses the unmodified normal-field evolution.
An independent periodic half-space benchmark checks direct Faraday,
the exact potential-field energy and a ramp-driven history against the
same work-equation compiler. Its square-root spectrum has a finite
magnetic energy and a convergent weak Faraday residual; the omitted
full-source curl does not have a global squared-integrable limit.
Thus nonmonotone pointwise curl errors alone do not justify changing
the physical problem or cancelling the cusp algebraically.

The native diagnostic also evaluates signed
:math:`\dot B_r+\operatorname{curl}_S E` throughout the response history
against fixed smooth footprint functions, and against SH tests above
the normal-state bandlimit. Its homogeneous angular :math:`H^{-1}`
norm weights residual coefficients by :math:`1/[\ell(\ell+1)]`, with
exact SH norms and a :math:`1/(4\pi)` RMS normalization. The excluded
mean normal rate is reported separately. Raising the *test* degree
can increase this measured residual by exposing previously invisible
source modes; it does not add states or filter E. Both diagnostic
quadrature and test-degree convergence must be checked.

These checks strengthen the validation; they do not replace evolving
field/ribbon convergence, current-defect volume-work checks or the
gap timescale assessment. In particular, the local half-space result
does not establish stability across the dipole equator or throughout
the curved gap. Independent singular normal amplitudes are now
implemented as the explicit Galerkin subspace below, with their full
finite-SH continuation, cross energies and induction pairings. Their
inclusion alone does not establish global gap convergence.

Independent dynamic normal enrichment
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``dipole_normal_embedding`` constructs a small normal-field subspace
inside a finer mean-free SH continuation. It keeps every low-degree
harmonic and appends the independent high-degree tails of

.. math::

   (1-\mu^2)^{|m|/2}\Phi_m(\varphi)
   \left\{
      \sqrt{[-\sigma(\mu-\mu_h)]_+},\quad
      \log|\mu-\mu_h|,\quad
      (\mu-\mu_h)\log|\mu-\mu_h|
   \right\},
   \qquad \mu=\cos\theta,\quad
   \mu_h=\sigma\sqrt{1-a/R}.

Each hemisphere and real Fourier phase has independent amplitudes.
The square-root term is the cap-current normal response; the logarithm
also permits the separating sheet's trace. These are approximation
functions, not new boundary laws. No coefficient depends on a chosen
conductance or is prescribed from the instantaneous FAC. Their smooth
extensions away from the footprint do not fix the field there: the low
harmonics remain free as well. The absent constant harmonic enforces
zero normal flux, and removing each profile's low-harmonic part avoids
duplicating retained modes. Unit surface-L2 normalization changes only
coordinates; it neither truncates singular values nor changes a field.

For embeddings :math:`P_I,P_M`, let
:math:`P=\operatorname{diag}(P_I,I_{\rm current},P_M)` and
:math:`y=P\widetilde y`. The **complete** discrete problem is

.. math::

   \widetilde H=P^THP,\qquad
   \widetilde C=P^TCP,\qquad
   \widetilde K=KP,\qquad \widetilde G=GP,

   (\widetilde H+\widetilde C)\dot{\widetilde y}
      =-\widetilde K^TS_I(\mathsf R_I\widetilde K\widetilde y+E_f)
       -\widetilde G^TS_M(\mathsf Z_M\widetilde G\widetilde y+E_d).

All additional amplitudes are evolved. This is not the replacement
:math:`q=Q\beta`, and no amplitude-rate or history term is discarded.
``DipoleGap`` applies the embeddings during assembly rather than
constructing the larger state's energy and then reducing it. The same
embeddings enter potential continuation, below-sheet field, all cross
energies, and every nonsymmetric volume-induction column. Boundary maps
are materialized once in bounded point batches. General current
coordinates and their physical net-current constraint are unchanged.

Both embeddings are optional ordinary ``LinearMap`` objects. A low-SH
selector is sufficient when a boundary needs no enrichment. The
``inner_Br_operator`` and ``outer_Br_operator`` always return SH
coefficients; the separate ``*_normal_coordinates`` maps select actual
state coordinates. An evaluation map's adjoint is **not** a state
selector in a non-orthogonal space. The independent attribution
diagnostic uses the selectors, preserving signed component sums.

``tests/test_gap_normal_space.py`` compares arbitrary distinct rectangular
embeddings with the full problem's congruences, including prescribed
outer-rate work and all full-impedance forcing maps on NumPy/JAX.
Independent Gauss--Jacobi moments verify the square-root coefficients;
an integration-by-parts identity in terms of Legendre functions of the
second kind independently verifies both logarithmic profiles and their
northern/southern reflection signs. At continuation degree 256, retaining
degree 96 and longitude orders through 3, doubling coefficient quadrature
from 516 to 1032 changes the unit-normalized tails by at most ``3.9e-9``
in surface L2 norm. This checks profile integration, not gap convergence.
The native-like history regression checks canonical saved coefficients,
both energy and induction equations, and signed physical residuals.

Current projection also integrates only matching absolute Fourier
orders before restoring cosine/sine coefficients. This is analytical
longitude orthogonality, not omission of modes. It retains the same
latitude nodes, endpoint logarithms and net-current embedding. A local
degree-256/order-3, current-degree-40 comparison at three radii (including
the floating-point neighbor below the upper sphere) changed setup time
from 0.880 to 0.133 seconds, with relative array difference ``8.7e-17``.
This measures that projection call, not the complete simulation.
Independent vector-quadrature tests include magnetic spaces with extra,
unforced longitude orders. The long native experiment already running
when this optimization was made does not include that speedup.

This remains a finite SH continuation. Increasing its maximum degree,
the retained smooth degree, source quadrature and current resolution
are separate convergence checks. A low-dimensional enriched state does
not justify reducing physical quadrature or omitting its high-degree
magnetic continuation. The full-band diagnostic residual need not
vanish at an enriched-space equilibrium; only its chosen Galerkin
tests are enforced. It is deliberately reported without cancellation.

The native diagnostic accepts ``--normal-subspace INNER_SMOOTH OUTER``:
the first value selects low SH plus the independent inner footprint
tails; the second selects an ordinary outer SH space. ``NORMAL`` in
``--resolution`` still sets the continuation degree. Saved state/rate
arrays expand both normal parts back to SH, so independent field
replay uses exactly the old physical representation. The report records
the evolved subspace and its smaller state count. These experiment files
are not yet curved ``Simulation`` restarts.

Native test of the enriched normal space
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The native experiment completed with continuation degree 256, inner
smooth degree 96 plus 42 footprint tails, outer degree 128, current
degree 40, current-field degree 128, 48 radial shells, boundary/source
order 256 and 16 radial nodes per shell. Its 2465 states are fewer than
the 4439 states of the corresponding full degree-256 normal space.
Setup took 1306 seconds and the complete experiment 2675 seconds; this
run predates the matching-Fourier projection optimization above.

The finite-system energy residual is ``1.44e-15``, induction-equation
residual ``2.44e-14``, and exponential/DOP853 history difference
``4.61e-9``. Nevertheless, the independent spatial checks **do not
accept this reduced approximation**:

.. list-table:: Final native ribbon residuals with dynamic normal enrichment
   :header-rows: 1

   * - Solution
     - Upper-reaching residual, microvolt/m
     - Relative to its required induction
     - Closed residual, microvolt/m
     - Relative to its required induction
   * - Total response
     - 4.667
     - 52.2%
     - 0.9326
     - 64.0%
   * - Correction
     - 1.095
     - 78.4%
     - 0.2170
     - 42.0%

These residuals are larger than in the earlier full degree-192 normal
space (3.377 and 0.7184 microvolt/m for the total response). This is a
comparison between approximation spaces, not a controlled one-parameter
refinement: the continuation degree, quadrature and retained normal
coordinates all changed. The result does not establish that enrichment
is unsuitable, but it rules out accepting this reduced configuration
as a converged substitute. It remains opt-in; the ordinary full SH path
and the guard against general curved ``Simulation`` evolution are
unchanged. No residual cancellation or damping was introduced.

With identical native input fits, comparison grid and output times, the
two correction histories differ by at most 0.404% in inner Br, 0.118%
in outer Br and 0.224% in sheet current, using each new history's peak
global RMS as its scale. Small changes in those fields do not control
their inductive endpoint differences. The normal-space reduction also
leaves a measurable Faraday residual **within** its degree-256
continuation band; this is not an algebraic solver error.

An independent replay of the saved full SH coefficients and actual
rates, without rebuilding or solving the evolution problem, gives a
final five-degree footprint weak residual of ``0.000775139 nT/s`` at
diagnostic order 512, compared with ``0.000775143 nT/s`` at order 385.
The angular :math:`H^{-1}` residual is ``0.000364860 nT/s`` at test
degree 256 and ``0.00209766 nT/s`` at test degree 512. The normal-rate
norm is ``0.000470512 nT/s``. The same degree-512 test gave
``0.00273183 nT/s`` for the older full degree-192 trajectory: this
particular weak norm improves while the ribbon and footprint residuals
worsen. None alone is a native acceptance certificate.

Reproduce the enriched experiment with the same fixed input fit:

.. code-block:: bash

   python -m scripts.tools.check_mage_impedance /path/to/Gamera_Dong \
       --run-log /path/to/Gamera_Dong/volt-019.out \
       --ionosphere-radius 6500000 \
       --output /tmp/mage-dynamic-footprint256.json \
       --resolution 256 40 128 48 256 --normal-subspace 96 128 \
       --steps 1098 1099 1100 --input-degree 20 --input-order 3 \
       --radial-orders 1 --radial-quadrature-order 16 --ribbon-order 24

The outstanding task is a jointly converged boundary/gap approximation,
including the non-smooth normal traces. It is not an unresolved choice
of time integrator, an omitted coordinate transformation, or merely
missing workflow serialization. The tests above do not establish
nonexistence of a continuum solution or justify changing the boundary
physics to reduce these residuals.

Controlled coupled comparison of normal spaces
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A subsequent experiment keeps the current space, magnetic continuation,
source quadrature, radial cells, upper normal space and native input
fixed while changing only the inner normal embedding. It selects
orders m=0 and m=1 from the **same degree-20/order-3 native fit**,
including both real phases. With the axisymmetric dipole, uniform
conductances and axisymmetric load used here, these longitude sectors
are invariant. A NumPy/JAX regression explicitly embeds them into a
larger Fourier space and checks the fields, H, C and complete evolution
without leakage into omitted orders. This is a controlled sector
experiment, not a full MAGE validation or a justification for filtering
longitude-dependent material laws.

The common settings are current degree 24, inner normal continuation
and current-field degree 384, outer normal degree 96, 64 cosine-spaced
radial cells, source/boundary order 400 and radial quadrature 12.
Each space starts at its own first-input equilibrium and evolves the
same native timestamps and 25% conductance increase. All five cases
come from congruences of one assembled H, H+C and boundary-work
operator. The reduced rate is solved in that space; it is not obtained
by projecting the already-solved full rate. The final correction gives:

.. list-table:: Inner-normal space at fixed continuation and current resolution
   :header-rows: 1

   * - Inner space
     - Total states
     - Cap error, microvolt/m
     - Closed error, microvolt/m
     - Error / required induction, cap / closed
   * - SH through 96
     - 803
     - 2.51535
     - 0.660579
     - 94.09% / 62.15%
   * - SH through 96 + 18 footprint tails
     - 821
     - 0.219648
     - 0.182624
     - 29.49% / 50.11%
   * - SH through 192
     - 1091
     - 0.594496
     - 0.111345
     - 60.94% / 19.82%
   * - SH through 192 + 18 footprint tails
     - 1109
     - 0.0997760
     - 0.170539
     - 16.24% / 46.16%
   * - SH through 384
     - 1667
     - 0.0922652
     - 0.173555
     - 14.83% / 47.08%

Every case has a negative maximum instantaneous unforced energy rate,
approximately -0.02317/s before the conductance change and -0.01865/s
after it. The enriched degree-192 correction history differs from the
full degree-384 history by ``8.49e-6`` in magnetic-energy norm, using
peak error divided by peak full-history norm. Its total-response
discrepancy is ``1.52e-5`` in the same norm. The independent DOP853
check differs from exponential evolution by ``2.12e-13`` in that norm;
the reduced induction solve residual is ``1.24e-16``. These are checks
of the finite coupled problem, not only the earlier frozen-source fit.
Independent replay of the last two histories reproduces endpoint E
within ``1.7e-18 V/m``. Doubling the normal-attribution quadrature from
48 to 96 changes its signed contribution by at most ``1.1e-18 V/m``;
the reported trace error is not that quadrature's integration error.

Thus the enriched space can efficiently represent this finer finite
solution, without prescribing its normal amplitudes from the currents.
It does **not** make that solution physically accepted: the full
degree-384 result still has substantial ribbon errors, and the closed
residual is worse than at degree 192. Pointwise endpoint errors need
not be monotone under spectral refinement. A coarser current-degree-12
comparison also improves some closed traces while leaving cap errors
large. Normal enrichment alone is not the complete remedy. These
results justify separating representation efficiency, radial stability
and joint spatial convergence; none can stand in for the other two.

.. _gap-reconstruction-redesign:

A better discretization target: physical traces and continuous currents
------------------------------------------------------------------------

The latest investigation favors changing the **magnetic approximation**,
not abandoning Faraday mapping or adding an exterior fluid model. The
target is still the same ideal, linearized, force-free gap with the chosen
passive upper impedance. That choice is not an exact transparent exterior,
and negligible gap inertia remains a declared physical approximation.

For exact admissible magnetic fields, the natural discretization is

.. math::

   H\dot x=-K^TS_I(RKx+E_f)-G^TS_M(ZGx+E_d),
   \qquad H_{ij}=\int {\mathbf b_i\cdot\mathbf b_j\over\mu_0}\,dV.

The same physical fields must define H, both boundary traces, the magnetic
continuation and ribbon flux. If those fields are evaluated approximately,
their energy and trace errors must be controlled independently. A positive
assembled metric and a stable history are insufficient by themselves.

This is **not** permission to delete C from the existing finite
``DipoleGap``. In the fixed native m=0,1 study above, doing only that changes
the correction history by about ``2.45e-4`` in magnetic-energy norm and
leaves the full-degree-384 ribbon errors at **16.30% cap / 48.08% closed**.
Removing the consistency term does not fix the reconstructed fields.
The first experiment below instead approximates the continuous magnetic-energy
form with a different physical trace space. It still uses cell currents.
The subsequent continuous-current experiment changes that reconstruction
too. Both remain inexact-form prototypes requiring independent convergence
checks, not replacements for the production assembly.

Magnetic-potential traces make the boundary current explicit
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For the current-free part of the perturbation, write
:math:`\mathbf b=-\nabla V`, with **magnetic** potential V in T m.
The lower potential is regular at the origin and normal B is continuous
through the ionospheric sheet. Define two freely evolving traces

.. math::

   u={V_I^+-V_I^-\over a},\qquad v={V_M\over R}.

Both have units tesla. These replace the two normal-field coordinates;
they are not electric voltages, additional exterior states, or imposed
relations between FAC and normal B. Their potential-field contributions
to the physical sheet current and upper magnetic load are simply

.. math::

   K_I=-{\widehat r\times\nabla_\Omega u\over\mu_0},\qquad
   g_M=+{\widehat r\times\nabla_\Omega v\over\mu_0}.

Normal B remains an output of the same harmonic boundary problem. For one
degree l, with rho=a/R, matching the regular and irregular solid harmonics
gives

.. math::

   q_I={l\over2l+1}(l+1+l\rho^{2l+1})u-l\rho^{l-1}v,
   \qquad q_M=l\rho^{l+2}u-lv.

Both q values point radially outward from Earth. Green's identity gives

.. math::

   2U={1\over\mu_0}\int_{S^2}(a^3u q_I-R^3v q_M)\,d\Omega.

The two cross coefficients agree exactly. Independent symbolic matching,
volume integration over the gap and lower sphere, and NumPy/JAX field
tests verify these signs, factors, units and both boundary currents in
``tests/test_gap_reconstruction.py`` and ``tests/test_symbolic_physics.py``.
For a finite SH space this is only an invertible coordinate change: it
cannot improve resolution on its own.

The useful change is to represent the **actual potential traces**, with
independent footprint amplitudes, before evaluating their continuation.
The prototype retains low harmonics and the three traces

.. math::

   \sin^{|m|}\theta\,\Phi_m(\varphi)
   \left\{|\mu-\mu_h|,\quad
     [\sigma(\mu-\mu_h)]_+^{3/2},\quad
     (\mu-\mu_h)|\mu-\mu_h|\right\},
   \qquad\mu_h=\sigma\sqrt{1-a/R}.

Their derivatives represent a current jump, cap-side square-root cusp and
slope jump. Their amplitudes are not prescribed from FAC or conductance.
The boundary law uses these gradients directly, not the derivative of a
truncated harmonic expansion. Interior harmonic continuation is a
separately checked evaluation of the declared trace, not its definition.
An on-footprint derivative is not a unique one-sided physical current.
These functions are an approximation space, not a complete local
singularity theorem for arbitrary Hall-coupled histories.

Analytic moments also avoid a large angular quadrature. Integrating the
terminating `Jacobi hypergeometric representation (DLMF 18.5.7)
<https://dlmf.nist.gov/18.5.E7>`_ gives

.. math::

   \int_c^1(x-c)^{\alpha-1}P_l(x)\,dx
    ={\Gamma(\alpha)\Gamma(l+1)\over\Gamma(l+\alpha+1)}
      (1-c)^\alpha P_l^{(\alpha,-\alpha)}(c).

Reflection and explicit polynomial terms give all three profiles.
Associated-Legendre recurrence retains every longitude order and both
phases. Independent weak-derivative quadrature checks the resulting
gradients with both SH normalizations and array backends.

Energy tails cannot be judged from a favorable trajectory
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The retained harmonic continuation does not contain all the energy of an
untruncated trace. In a deliberately stronger check, some combinations of
the footprint modes gain appreciable energy when that continuation is
extended, even though the tested native history barely changes.
The analytic moments permit summing the missing positive energy without
adding evolving amplitudes or constructing a very-high-degree SH basis.
Only the small footprint/footprint block needs this extra calculation.
Cross energy with retained smooth and outer harmonics is zero by
orthogonality, not discarded numerically.

For the degree-192 trace space, successive energy cutoffs 768, 1536, 3072,
6144, 12288 and 24576 give maximum relative metric increments **28.82%,
9.80%, 3.03%, 0.884% and 0.246%**, respectively, normalized by the new
metric. These are full-coordinate Rayleigh-quotient checks, not individual
column comparisons. The last increment is **not** a rigorous bound on
the remaining infinite tail. A regression verifies that changing the
continuation while summing through the same energy degree preserves the
same physical gradients and complete metric, after the explicit coordinate
rescaling. No diagonal shift, singular-value cutoff or damping is used.

Controlled native result and its remaining error
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Keep the previous native input, current degree 24, current-field degree
384, 64 cosine radial cells, source/boundary order 400 and outer smooth
degree 96. Replace the inner space with degree 192 plus 18 independent
potential traces: the state count remains **1109**. The complete coupled
evolution, including its own initial equilibrium, gives:

.. list-table:: Final correction ribbon residual in the same native sector
   :header-rows: 1

   * - Discretization
     - Cap, microvolt/m
     - Closed, microvolt/m
     - Error / required induction, cap / closed
   * - Previous normal enrichment, H+C
     - 0.099776
     - 0.170539
     - 16.24% / 46.16%
   * - Only remove C from that problem
     - 0.107748
     - 0.171063
     - 17.56% / 47.03%
   * - Actual potential gradients; continuation 384
     - 0.035900
     - 0.037791
     - 6.16% / 7.89%
   * - Continuation 768; energy through 24576
     - 0.035901
     - 0.037791
     - 6.16% / 7.89%

This is a different approximation space and form assembly, not evidence
that relabeling variables improves a fixed finite problem. Doubling the
continuation changes these particular residuals by less than 0.01%; the
larger energy sum does not remove them either. An independent DOP853 check
of the continuation-768 evolution agrees with exponential integration to
``2.1e-10`` in peak magnetic-energy norm. None of these checks establishes
joint current/radial/trace convergence or full-longitude native validation.
The closed residual is now primarily the remaining gap/current component,
not the previously dominant unrepresented boundary-DF component.

The next reconstruction step was consequently to integrate the **varying**
projected current against the radial Green function, rather than define a
different constant current in each shell. The prototype splits its
quadrature at the observation radius, treats the upper endpoint logarithm
in apex coordinates, and retains the same two normal-field conditions.
It adds no radial dynamical states. Independent manufactured poloidal
fluxes and the separately derived smooth force-free Poisson solution
verify the complete magnetic field, including resonant radial logarithms,
on NumPy and JAX. The coupled prototype below now uses this reconstruction,
including the junction and their common magnetic energy. Joint convergence
of the physical state space remains a separate requirement.

These candidate constructions live in
``scripts/tools/check_gap_reconstruction.py``. They are **not** enabled
in ``Simulation`` and do not replace the existing C-based assembly.
The coherent target is one accurately evaluated, physically admissible
magnetic space, with its actual boundary traces and a symmetric physical
energy pairing. Neither a small matrix residual nor energy stability
alone is an acceptance criterion. Faraday mapping remains the kinematic
identity; its compatibility with the chosen boundary laws must still be
demonstrated by the independent gap and endpoint checks.

Continuous-current integration and the grazing endpoint
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The connected-current experiment now evaluates the radial Green integrals
and tabulates the **magnetic flux**, not independently interpolated magnetic
components. For each retained harmonic,

.. math::

   S_l={r^2 b_{r,l}\over l(l+1)},\qquad S_l'=r b_{\mathrm{cf},l}.

Cubic Hermite interpolation of S and its known derivative gives both
components. Consequently the tabulated field is solenoidal, including
across panels, and retains the two normal boundary conditions. It is still
an approximation to the continuous current-generated field: its curl and
off-node accuracy require refinement. Tabulation adds no evolving radial
amplitudes. The common current/junction energy is assembled as a positive
Gram of these same fields, with all mixed terms retained.

Refinement exposed a nonuniformity in the first Green quadrature. Applying
an apex coordinate only to the branch ending **exactly** at R did not
resolve the other branch as its upper endpoint approached R. Both branches
now use :math:`c=\sqrt{(R-r)/R}`. Merely increasing ordinary Gaussian order
still converges slowly for the endpoint logarithm, so its known part is
integrated explicitly. The cap projection contains

.. math::

   \sqrt{r/R}\operatorname{asinh}\sqrt{r/(R-r)}
   =\sqrt{r/R}\,[\log(1+\sqrt{r/R})-\log c].

The coefficient of log(c) follows from the actual cap-endpoint current
numerator, including its longitude phase. Subtracting this known term at
the samples and restoring its integral with logarithmic weights does not
change the current, smooth the interface or introduce a cutoff. Remaining
regularity and angular-projection errors must still converge.

For a panel :math:`c=c_0+(c_1-c_0)t`, the weights integrate the Legendre
moments of log(c). At :math:`c_0=0`, these moments are

.. math::

   M_0=\log c_1-1,\qquad
   M_n={(-1)^{n+1}\over n(n+1)}\quad(n\geq1).

For :math:`c_0>0`, integration by parts and
`Neumann's integral <https://dlmf.nist.gov/14.12.E13>`_ give

.. math::

   M_n={(-1)^n\over2n+1}\,[Q_{n+1}(z)-Q_{n-1}(z)],\qquad
   z={c_1+c_0\over c_1-c_0},\quad n\geq1.

Here Q is the ordinary Legendre function, equal to n! times the Olver
normalization used in the cited DLMF formula. An equivalent expression
derived from Rodrigues' formula avoids recurrence underflow for narrow
panels. The two expressions evaluate the same moments; this is numerical
conditioning, not a change of physical equations. The remaining kernel
and coefficient interpolation is finite-order quadrature, not an exact
solution for arbitrary currents.

An independent manufactured flux
:math:`S=(R-a)^2x(1-x)^2\log(1-x)`, with :math:`x=(r-a)/(R-a)`, has zero
S and S' at both ends and a logarithmic current source. At order 64 the
new quadrature recovers its radial and tangential coefficients through
degree 24 to maximum absolute errors ``1.6e-13`` and ``1.2e-14`` in the
unit-amplitude, a=1, R=2 test, including points within ``1e-7`` of R.
The earlier mixed-coordinate rule gives errors about ``1.9e-3`` and
``7.4e-5`` in that same test. SymPy independently differentiates the
manufactured flux and checks the endpoint logarithmic moments. This is
a regression for the quadrature, not a bound on a MAGE solution.

The reproducible experiment is ``scripts/tools/check_mage_reconstruction.py``.
It consumes the fixed JSON/NPZ input fit saved by ``check_mage_impedance``
and a separately generated continuous-current table. It selects a Fourier
sector of that fit without refitting, retains the exact native time knots,
and reports independent ribbon/normal-Faraday residuals and physical-energy
growth. Its sheet and upper boundary laws are unchanged. A synthetic saved
workflow is checked against independent DOP853 integration in magnetic-energy
norm. No new production model or magnetospheric degrees of freedom have
been introduced.

.. code-block:: bash

   python -m scripts.tools.check_gap_reconstruction \
       --inner-radius 6500000 --outer-radius 9567149.797516344 \
       --dipole-moment=-7684585057622637 --degree 384 --max-order 1 \
       --current-degree 24 --panels 128 --green-order 64 \
       --source-order 400 --output current_table.npz
   python -m scripts.tools.check_mage_reconstruction fixed_input \
       --table current_table.npz --continuation 768 --inner-degree 192 \
       --outer-degree 96 --energy-degree 24576 --boundary-order 800 \
       --output continuous_response

.. _gap-continuous-native-check:

Coupled refinement: better ribbons do not yet certify local Faraday
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The continuous reconstruction has now been replayed on the same native
m=0,1 input sector and three native timestamps, without refitting the
input. Each case uses its own first-input equilibrium, the same 25%
conductance increase, and the same physical sheet and upper impedance.
The inner trace includes the 18 independent footprint profiles. The
continuation degree is 768, current-field degree 384, upper-potential
degree 96 and normal-energy sum extends through 24576. Continuous tables
have 128 cosine-spaced panels; source order is 400 and boundary order 800.

.. list-table:: Final correction on the same six cap and three closed ribbons
   :header-rows: 1

   * - Reconstruction / current degree / inner trace degree
     - States
     - Cap, microvolt/m
     - Closed, microvolt/m
     - Residual / required induction, cap / closed
   * - Previous cell currents / 24 / 192
     - 1109
     - 0.0359013
     - 0.0377906
     - 6.16% / 7.89%
   * - Continuous / 24 / 192
     - 1109
     - 0.0297876
     - 0.00650543
     - 5.09% / 1.35%
   * - Continuous / 24 / 384
     - 1685
     - 0.0221339
     - 0.00108991
     - 3.70% / 0.227%
   * - Continuous / 48 / 384
     - 1901
     - 0.00472206
     - 0.00117649
     - 0.800% / 0.245%
   * - Continuous / 48 / 576
     - 2477
     - 0.00462783
     - 0.000253288
     - 0.785% / 0.0528%

These are unweighted RMS errors over fixed, off-grid probes, away from the
separating sheet. The denominator is the **required inductive change**, not
the much larger total endpoint electric field. Increasing current degree
strongly improves the cap residual, but the closed residual is not monotone.
This is evidence for improving the magnetic approximation, not a proof of
convergence at the separating sheet or for the full native longitude range.
The older cell case uses its stated 64-cell, order-400 discretization;
the later continuous rows are not a claim that only one numerical control
differs from that baseline.

Two independent integration checks separate these improvements from an
accidentally stable quadrature:

* At current degree 24 and inner trace degree 384, increasing logarithmic
  Green order 64 to 96 changes the correction history by ``7.52e-9`` in
  peak magnetic-energy norm. The cap ribbon percentage changes from
  3.69796% to 3.69647%; the closed percentage is 0.226625% in both.
* At current degree 24, increasing common current/junction energy quadrature
  from 32 radial panels and angular order 128 to 64 panels and order 256,
  retaining radial Gaussian order 12, gives a maximum relative metric
  increment ``6.63e-6``. This is the largest absolute generalized eigenvalue
  of :math:`(H_{\mathrm{new}}-H_{\mathrm{old}},H_{\mathrm{new}})`, checking
  every current-coordinate combination. It is not an infinite-refinement
  error bound or a check of the separately summed normal-field energy.
  The same refinement at current degree 48 gives ``2.93e-5``.

The maximum instantaneous unforced :math:`\dot U/U` is approximately
``-0.0187722 /s`` in these continuous cases. The energy-form construction
enforces dissipative boundary work; this does not independently establish
that the reconstructed fields satisfy every local equation.

In particular, the independent **radial Faraday check is still not passed**.
For current degree 48 and inner trace degree 384, the residual
:math:`\dot b_r+\operatorname{curl}_S E` is 5.40% at the ionospheric cap
endpoints and 3.17% at their upper endpoints, relative to their local curl
RMS. On the closed lines the two endpoint errors are about 62.0% and 97.6%.
Their absolute RMS residuals are ``2.33e-13`` and ``2.57e-13 T/s``: small
in absolute units, but not small compared with the modeled radial rate.
Small integrated ribbon error can coexist with poorly resolved derivatives.
Increasing the inner trace degree to 576 improves the integrated closed
residual, but its local closed-endpoint errors remain 61.4% and 90.6%,
with absolute RMS residuals ``2.63e-13`` and ``2.96e-13 T/s``. Its cap
endpoint errors are 10.3% and 3.17%. Strong local convergence has therefore
not been demonstrated by that refinement.

An independent boundary replay using the physical potential gradients
reproduces these residuals. Reducing the fourth-order derivative step from
``1e-4`` to ``2.5e-5`` radians changes the combined curl by only ``7.91e-8``
relatively. Extending just the evaluated normal-rate tail from degree 768
through 6144 changes the maximum rate by ``3.97e-16 T/s`` and leaves the
closed relative errors near 61.9% and 97.5%. Neither diagnostic derivative
error nor that continuation tail explains the failure. The replay CLI
exposes ``--derivative-step`` so this check can be repeated independently
of ribbon quadrature.

Independent weak tests isolate where the normal equation is being lost.
They integrate the actual boundary E by parts on a separate grid, split
at both footprints and the edges of fixed five-degree test bands. No
induction matrix enters. At Gaussian order 512 per interval, the angular
:math:`H^{-1}` residual through the **retained** trace degree is
``2.37e-18 T/s`` for degree 384 and ``2.90e-18 T/s`` for degree 576.
The normal-rate norm is ``4.71e-13 T/s``. Testing both solutions instead
through degree 768 gives ``1.20e-15`` and ``6.64e-16 T/s``. Those larger
residuals are resolved outside the retained smooth trace space, not an
unconverged linear solve. Changing independent quadrature from order 256
to 512 changes the degree-768 norms by 0.35% and 0.13%, respectively;
the much smaller retained-space residuals still decrease with quadrature.
The footprint-band weak residual also decreases from ``2.40e-17`` to
``5.40e-18 T/s`` between the two state spaces. These finite weak tests
are not upper bounds on the untested spatial tail and do not supersede
the failed pointwise check.

No boundary field has been projected to make these checks pass. No C term
has been removed from ``DipoleGap``, and no resistivity, smoothing, damping
or exterior fluid state has been added. The next acceptance question is
joint convergence of the actual boundary trace and current spaces in
both integrated and local Faraday tests. Until that succeeds, the
continuous-energy formulation is a promising discretization target,
**not a validated complete MAGE model**.

Exact footprint continuity exposes a missing acceptance test
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The nine off-interface probes do not detect an electric jump exactly at
the separating footprint. For the represented finite-energy magnetic
fields, :math:`\dot b_r` contains no footprint delta function. Surface
Faraday therefore requires continuity of E_phi there. This is the same
Maxwell transmission condition derived above, not a new material law.

The jump can be evaluated analytically. In the direction of increasing
colatitude, the represented volume-current field is continuous and finite
SH fields are continuous. Only the junction and the explicit
:math:`|\mu-\mu_h|` potential profiles contribute:

.. math::

   [K_\theta]=-{[b_\varphi]\over\mu_0},\qquad
   [K_\varphi]=-{[\nabla_\Omega u]_\theta\over\mu_0},\qquad
   [E_\varphi]={\eta_H\widehat B_{0r}[b_\varphi]
                          -\eta_P[\nabla_\Omega u]_\theta\over\mu_0}.

For each signed Fourier phase, :math:`[b_\varphi]=\sigma\beta/\sin\theta_h`,
with sigma=+1 at the northern footprint and -1 at the southern footprint.
The derivative jump of an unnormalized profile is
:math:`2\sin^{|m|+1}\theta_h`; its coordinate normalization is retained
explicitly. The other two profiles have continuous first derivatives.
``footprint_gradient_jumps`` evaluates these exact traces, with tests
against both one-sided gradients and both SH normalizations on NumPy/JAX.
The replay now always reports the resulting electric-jump Fourier
coefficients and longitude RMS; it does not estimate them by sampling
an arbitrary distance from the interface.

At current degree 48, the final correction's exact E_phi jump has longitude
RMS **81.80 / 81.66 microvolt/m** at the north/south footprints for inner
trace degree 384. At degree 576 it is **82.25 / 82.20 microvolt/m**.
Those jumps do not decrease with this refinement. Direct one-sided
evaluation approaches the same limits. Thus the small ribbon residuals
cannot establish even distributional interface compatibility of this
finite reconstruction.

A controlled counter-experiment explicitly tied the six jump-profile
amplitudes to the junction amplitudes using the above equation. It removed
six independent coordinates, retained the same uniform Hall/Pedersen ratio
in both histories, and transformed H, boundary work and forcing by the
same congruence. This is not smoothing, but it is also **not a successful
repair**: the independently tested degree-768 weak residual increased
from ``1.20e-15`` to ``4.56e-14 T/s`` in the degree-384 space, and from
``6.64e-16`` to ``3.56e-14 T/s`` in the degree-576 space. Local closed-line
errors remained order one. Energy stability survived, illustrating again
why it is insufficient. This constraint-only experiment has not been
incorporated into the model.

The boundary space must represent both the correct interface limit and
the surrounding, history-dependent response. For the cap currents, the
existing coordinate :math:`u_c=\sqrt{1-f/f_c}` compresses high polynomial
orders into very small physical distances from the footprint. Increasing
one global SH degree, or fixing only a leading jump coefficient, need not
resolve those profiles efficiently. A topology-aligned, continuous
potential-trace space using the cap and closed-region coordinates is the
next representation to investigate, with independently converged magnetic
continuation and energy. That is a proposed discretization improvement,
not an already demonstrated solution or a reason to change Faraday's law,
the prescribed MAGE evolution or the exterior impedance.

.. _gap-regional-traces:

Topology-aligned potential-trace prototype
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``scripts/tools/check_regional_traces.py`` now implements that proposal
as an experiment, not a new ``Simulation`` option. It changes the
approximation of the inner magnetic-potential jump :math:`u=[V]_I/a`;
it does not add an electric-potential state, an exterior state or a new
material law. Its coordinates are fixed physical amplitudes in tesla,
independent of harmonic continuation and energy cutoffs.

For :math:`\mu=\cos\theta`, :math:`c=\sqrt{1-a/R}` and
:math:`s_h^2=a/R`, use :math:`x=\mu/c` in the closed band and
:math:`v=\sqrt{(\mu^2-c^2)/s_h^2}` separately in each cap. Besides
global 1 and mu profiles, the regional functions are

.. math::

   F_{k,\mathrm{closed}}(x)
      &=\frac{\sqrt{2k+3}}{2(k+1)}(1-x^2)P_k^{(1,1)}(x),\\
   F_{k,\mathrm{cap}}(v)
      &=\frac{2\sqrt{2k+2}}{k+2}v^2P_k^{(-1,2)}(2v-1).

Extend each regional function by zero outside its own region, and
multiply by :math:`\sin^{|m|}\theta` and a real Fourier phase. They
vanish at the footprints, so the assembled potential is continuous.
The global profiles supply interface values; the global m=0 constant
is an unused gauge. Analytic derivatives are

.. math::

   \partial_\mu F_{k,\mathrm{closed}}
      &=-\sqrt{2k+3}P_{k+1}(x)/c,\\
   \partial_\mu F_{k,\mathrm{cap}}
      &=2\mu\sqrt{2k+2}P_k^{(0,1)}(2v-1)/s_h^2.

No derivative divides by the vanishing grazing coordinate. These
functions permit the actual derivative jump and square-root cusp;
neither is smoothed. Harmonic continuation uses independent regional
Gaussian quadrature and a recurrence that retains Schmidt normalization
throughout. Boundary work uses the analytic gradients, including their
untruncated tails. Magnetic energy sums the same functions and their
cross terms, with a separately specified harmonic cutoff. Increasing
that cutoff does not add evolving degrees of freedom.

``check_mage_reconstruction --trace-space regional`` selects this
prototype and requires an explicit ``--trace-quadrature``. Here
``--inner-degree`` is a regional polynomial degree, not an SH degree.
The optional ``--enforce-footprint-continuity`` is a controlled test of the
necessary Maxwell transmission condition derived above. For this
uniform-conductance, zero-wind benchmark, eliminate one cap coefficient
per phase and footprint to enforce :math:`[E_\varphi]=0`, then transform
energy, work, forcing and field maps with the same embedding. The fixed
Hall/Pedersen ratio permits one embedding for both conductance histories.
This benchmark constraint is not a general treatment of varying
conductance, wind forcing or initial interface incompatibility.

Independent NumPy/JAX tests check the weak gradient identity, true
one-sided jumps, finite pole values and invariance of the physical
functions under continuation refinement. Synthetic-history tests compare
exponential and adaptive integration and check the reduced coordinate
embedding. These are implementation checks, not native convergence.

The first energy audit also exposes a cost of the cap coordinate:
high-degree polynomials can concentrate in a very narrow physical
latitude interval. At native geometry, degree-24 traces have worst-case
relative energy increments of **71.18%** from harmonic cutoff 2048 to
4096 and **46.00%** from 4096 to 8192. Doubling the latter's regional
quadrature from 4096 to 8192 changes the metric by less than
``1.7e-9`` in relative Rayleigh quotient. Thus this is missing harmonic
energy, not quadrature error. The same 4096-to-8192 increment is **0.117%**
in the nested degree-6 space. These are measured finite-cutoff increments,
not bounds on the remaining infinite tail. A high polynomial degree with
an underresolved positive energy matrix must not be presented as a
converged solution.

Extending the energy audit to cutoff 32768 gives the following largest
relative Rayleigh increments. Each comparison retains exactly the same
physical trace functions and uses separately refined quadrature.

.. list-table:: Finite energy increments, not infinite-tail bounds
   :header-rows: 1

   * - Regional degree
     - 8192 to 16384
     - 16384 to 32768
   * - 6
     - 0.03224%
     - 0.00865%
   * - 12
     - 1.1167%
     - 0.3466%
   * - 24
     - 24.922%
     - 11.518%

At cutoff 32768, doubling quadrature from 16384 to 32768 changes the
degree-24 energy by less than ``6.6e-9``. The degree-24 history trial at
cutoff 4096 was stopped without accepting its spatial diagnostics.
For the degree-6 histories, replacing cutoff 8192 by 32768 changes the
reference and response by less than ``7e-10`` in relative magnetic-energy
norm. This separates the low-degree trajectory's spatial failure from
its energy-tail error; it does not validate high-degree energies.

The replay also accepts ``--current-degree`` to select an exact nested
space from a higher-degree Green table. The same normalized raw
polynomials are injected into the stored space, retaining the global
current-balance constraint. The magnetic arrays are restricted by this
explicit coefficient embedding, not fitted again. This allows current
and potential resolution to be tested together without recomputing or
changing the native forcing. The saved embedding and a direct alpha
evaluation test check that the reduced coordinates represent the intended
physical currents.

The native experiment retains the same three stored MAGE samples and
their m=0,1 sector, current degree 48, current-field degree 384,
continuation degree 768 and outer degree 96. The native fit, impedance,
sheet resistances and 25% conductance change are unchanged. It starts
each finite space at its own first-input equilibrium, not a measured
native gap state. Boundary quadrature is 800; the following ribbon
values use order 2 on each of the 128 radial table intervals.

.. list-table:: Regional trace refinement, without the interface constraint
   :header-rows: 1

   * - Regional degree
     - Inner potential coordinates
     - Total states
     - Cap ribbon error (microvolt/m)
     - Closed ribbon error (microvolt/m)
   * - 6
     - 68
     - 799
     - 112.202
     - 0.02912
   * - 12
     - 122
     - 853
     - 4.6026
     - 0.004234
   * - 24
     - 230
     - 961
     - 0.008461
     - 0.0004806

Degree 6 uses energy cutoff 8192; degrees 12 and 24 use 32768, each
with equal-order regional quadrature. At degree 24 the ribbon errors
are **1.436%** of the required inductive change on the cap lines and
**0.1001%** on the closed lines. This is substantially more compact
than the earlier 2477-state degree-576 global trace experiment, whose
errors were 0.785% and 0.0528%. It is not more accurate at every probe
or a demonstrated net setup-time improvement.

A separate replay contracts the saved physical histories before field
evaluation and doubles the ribbon quadrature from 2 to 4. In the
unconstrained degree-24 case, the reconstructed inductive vector changes
by ``6.1e-16 V/m`` RMS on cap lines and ``1.8e-13 V/m`` on closed lines
(rounded up). The latter is less than ``3.7e-7`` of the required inductive
change. Thus the reported ribbon residuals are not primarily caused by
the order-2 ribbon quadrature.

The exact footprint jump remains **77.90 microvolt/m** at both
footprints, close to the old global trace experiment's roughly 82.
With the interface constraint, it vanishes to rounding error, but
the cap ribbon residual rises to **5.764%**. The closed residual stays
at 0.1001%. Both variants are dissipative. Neither passes the local
radial-Faraday test: the unconstrained closed-line endpoint residuals
are **49.4% / 73.3%** of their local curls; the constrained values are
**61.3% / 86.7%**. Reducing the differentiation step fourfold changes
the total sampled curl by less than ``4.4e-8`` relatively. These are
resolved diagnostic failures, not a finite-difference-step artifact.

Independent degree-768 weak tests give angular H^-1 residuals near
``1.72e-15 T/s`` without the constraint and ``8.85e-15 T/s`` with it,
against a normal-rate norm of ``4.71e-13 T/s``. This finite-test norm
does not bound the untested tail or replace the exact interface test.
Doubling its regional quadrature from 256 to 512 changes those norms
by about 0.06% and 0.002%, respectively. The high-degree native
histories themselves are insensitive to the energy-cutoff change
8192 to 32768: relative magnetic-history changes stay below
``1.2e-9`` and final-rate changes below ``1.6e-7``. That does not
remove the poor worst-direction energy convergence noted above.

Selecting current degree 6 or 12 while retaining trace degree 12 also
does not resolve the cap mismatch: the respective cap ribbon errors
are 23.93 and 6.254 microvolt/m. Thus simply lowering the current
resolution is not a fix. The fixed-current trace refinement is useful,
but local compatibility, energy convergence and both physical spaces
still have to converge together.

**Conclusion:** this prototype earns a much smaller evolving trace
space, not acceptance of the complete curved-gap formulation. The
necessary electric transmission condition is now testable within that
space, but imposing it alone still does not validate the surrounding
solution. Do not introduce damping or redefine the boundary law to
hide those residuals, and do not infer a failure of Faraday's mapping
identity from an unconverged magnetic approximation. The production
guard remains unchanged.

One reproduction command, using the previously described fixed input
and current table, is

.. code-block:: bash

   python -m scripts.tools.check_mage_reconstruction /path/to/fixed-input20 \
       --table /path/to/continuous-current48-field384-log128-q96.npz \
       --trace-space regional --inner-degree 24 \
       --continuation 768 --outer-degree 96 --boundary-order 800 \
       --trace-quadrature 32768 --energy-degree 32768 \
       --ribbon-order 2 --trace-order 24 --output /path/to/regional24

Repeat with ``--enforce-footprint-continuity`` for the constrained case.
The replay writes a separately named ``-assembly.npz`` checkpoint
before the expensive diagnostics and promotes it to the final arrays
only when they finish. An interrupted assembly is not a completed
physical audit.

Interior electric-field reconstruction
---------------------------------------

``ribbon_electric_field_operators`` reconstructs full E along a fixed
field-line chart. The dipole geometry supplies spherical components and
includes the apex; the operator itself also accepts traced Cartesian
geometry. It returns two ordinary LinearMaps, not another electric-field
state:

.. code-block:: python

   transport, induction = ribbon_electric_field_operators(ribbon)
   E_end = transport(E_start) + induction(B_dot)

``E_start`` is the full ideal electric field at the starting point;
``B_dot`` contains the full magnetic rate on the ribbon quadrature.
Composing ``induction`` with ``gap.field_operators(...)`` gives reusable
maps from both the dynamic state rate and the prescribed outer-normal
rate. Fixed geometry needs no separately integrated ribbon history.

In field-line coordinates :math:`(u^1,u^2,s)`, define
:math:`e_i=\mathbf E\cdot\mathbf X_i` and
:math:`b_{ij}=\mathbf b\cdot(\mathbf X_i\times\mathbf X_j)`.
Ideality sets :math:`e_s=0`, so Faraday gives

.. math::

   \partial_s e_i=-\partial_t b_{si},\qquad
   \mathbf E=e_1\nabla u^1+e_2\nabla u^2.

For a dipole the labels are psi and phi. Their gradients remain usable at
the apex: no component is reconstructed by dividing by B0r. The third
Faraday equation propagates because

.. math::

   \partial_s(\partial_1e_2-\partial_2e_1+\dot b_{12})
   =\partial_t(\partial_s b_{12}-\partial_1b_{s2}+\partial_2b_{s1})=0

when the magnetic rate is solenoidal. This implication is checked
symbolically. Manufactured fields with all three E components and
longitude dependence independently verify reconstructed E and its full
spherical curl on NumPy/JAX, for both dipole polarities and path directions.

This construction does not repair a starting-boundary inconsistency.
Writing :math:`\mathbf R=\dot{\mathbf b}+\nabla\times\mathbf E`, exact
transport and solenoidal magnetic rate imply

.. math::

   \mathbf R=\lambda\mathbf B_0,\qquad
   \mathbf B_0\cdot\nabla\lambda=0,\qquad
   \lambda={\dot q+\operatorname{curl}_S\mathbf E_I\over B_{0r,I}}.

The last expression is evaluated only at the diagnostic's nongrazing
footpoints. It explains how an unresolved sheet curl appears inside the
gap; changing the transported E to suppress it would change the sheet law.

``check_dipole_gap.py --interior`` evaluates 18 fixed off-grid probes,
including both cap branches and closed-line apices. It independently
differences reconstructed E and the starting sheet E, halves the derivative
step, and compares the residual with the propagated sheet residual above.
These are probe RMS values, not volume norms or distributional-current
checks. At 20 s with the existing uniform 0.1/0.03 Ohm sheet:

.. list-table:: Interior residual relative to magnetic-field rate
   :header-rows: 1

   * - Axisymmetric SH degree / flux bins per region
     - Full residual
     - Discrepancy from transported sheet residual
   * - 12 / 3
     - 17.01%
     - below 1e-10
   * - 24 / 6
     - 23.44%
     - below 1e-10
   * - 48 / 12
     - 16.74%
     - below 1e-10

The nonmonotone pointwise residual is not a convergence certificate.
Nor is it a relative error in E itself. Endpoint electric-field mismatches
are reported independently and remain substantial in these coarse spaces.

For the longitude-dependent degree-12 / flux-3 / 24-cell example, the full
residual is 1.808%. Integrating across unsplit radial-cell boundaries
introduced an additional transport discrepancy of about 0.1% at Gaussian
order 96. Splitting at the known cell crossings, using order 8 per interval
and a 5e-5 radian/relative-radius derivative step, reduces that discrepancy
to 2.5e-8. Halving the step from 1e-4 gives approximately fourth-order
convergence. E parallel to B0 is at roundoff. This distinguishes quadrature
error from the retained sheet residual; it does not establish force-free
accuracy of the non-axisymmetric magnetic space.

.. code-block:: bash

   python -m scripts.tools.check_dipole_gap --resolution 12 3 24 \
       --time 20 --ribbon-order 96 --interior --interior-order 8

The optional ``radial_breaks`` in ``dipole_ribbon_quadrature`` split both
crossings of each sphere. This is integration over the existing field,
not a smoothing or a change to the differential equations.

.. _dipole-current-basis:

Connected current basis and the grazing limit
----------------------------------------------

``DipoleCurrentBasis`` is an alternative to finite flux/longitude patches
inside the experimental ``DipoleGap``. It changes the representation of
the existing current state, not the equations or the upper boundary law.
It does not add a magnetosphere model. Both choices use the same global
magnetic energy, sheet Ohm law, Alfvén response and time integrator.
The magnetic reconstruction still has independent SH and radial resolutions;
an exact current representation is not an exact magnetic reconstruction.

For a centered dipole, define the invariant flux label

.. math::

   f={a\sin^2\theta\over r},\qquad f_c={a\over R}.

The three connected regions are closed lines, the northern cap and the
southern cap. Closed lines share alpha between their two ionospheric ends;
cap amplitudes are independent. Real Fourier phases retain both sine and
cosine orders. Multiplication by :math:`f^{|m|/2}` retains their polar
regularity. Normalized polynomials resolve the remaining coordinate.
The polynomial spaces are nested: increasing degree does not refit old
functions or move a patch boundary.

Closed modes expand alpha directly in polynomials of
:math:`z=2(f-f_c)/(1-f_c)-1`, using
:math:`\sqrt{2k+1}P_k(z)`. On a cap, use instead

.. math::

   u=\sqrt{1-f/f_c}=|\cos\theta_M|,\qquad
   \alpha={a^2\over\mu_0\mathcal M}
      f^{|m|/2}{\sqrt{2k+|m|+1}P_k^{(|m|,0)}(2u-1)\over u}
      \{\cos(m\varphi),\sin(m\varphi)\}\,\beta_k.

The closed polynomials are orthonormal in the unit interval flux label
:math:`(f-f_c)/(1-f_c)`; the cap polynomials are orthonormal in
:math:`(1-u)^{|m|}du`. These are the standard
`Jacobi orthogonality and normalization <https://dlmf.nist.gov/18.3>`_
after changing the interval. The actual squared upper-normal-current
weight is :math:`(1-u^2)^{|m|}`. Its remaining factor
:math:`(1+u)^{|m|}` lies between 1 and :math:`2^{|m|}`, giving a
degree-independent bound on this cap Gram's condition number. No mode
is removed and the polynomial span is unchanged. The normalization is
an explicit choice of coefficient units within that span, not energy
whitening or a parameter selected from the solution.

This follows the geometry of normal current at the upper sphere:
:math:`j_r=\alpha B_{0r}` and :math:`B_{0r}\propto\pm u`. A regular
upper normal current need not imply bounded alpha near a tangent line.
The cap basis admits this limit rather than forcing the normal current to
vanish there. It also contains bounded alpha: its numerator can include
the factor u. This is a choice of approximation space, not a claim that
every solution must have a singular current.

Flux integrals use :math:`df=-2f_cu\,du`, which cancels the denominator
analytically. No cutoff, shifted latitude or artificial sheet width is
used. Fourier integration is analytic; latitude quadrature splits only at
physical connectivity boundaries. The one zero-net-current constraint
equates the constant axisymmetric cap integrals and is removed with an
orthonormal QR embedding. No physical mode is discarded by an SVD tolerance.

An integrable alpha of this form need not have a finite squared-current
integral. Magnetic energy and field traces can still be finite: for the
axisymmetric unit cap mode, the dimensionless flux primitive is

.. math::

   I(f)=\begin{cases}
      2f_c\left(1-\sqrt{1-f/f_c}\right),&f<f_c,\\
      2f_c,&f\geq f_c,
   \end{cases}
   \qquad b_\varphi={a I(f)\over r\sin\theta}.

This independent finite magnetic field is tested under SH refinement.
The separate delta-current sheet at the cap/closed boundary remains a
different contribution; it is not replaced by the integrable volume mode.
Point traces on the separator are undefined; the tangent upper point is
rejected explicitly. Local current checks use fixed off-interface probes and
are labelled as such. Neither those probes nor a finite SH reconstruction's
RMS is a global current L2 convergence certificate.

The native coupled study and its remaining discrepancies are recorded in
:ref:`gap-current-basis-convergence`. This basis is opt-in; the ordinary
curved ``Simulation`` mode remains disabled.

.. _igrf-inductive-mapping:

Independent non-dipole geometry check
--------------------------------------

Faraday mapping does not require a conserved longitude, a dipole, or a
particular spectral basis. For any regular **fixed** field-line chart,
the preceding covector equation gives

.. math::

   e_i(s_2)-e_i(s_1)
   =-\partial_t\int_{s_1}^{s_2}
     \mathbf b\cdot(\mathbf X_s\times\mathbf X_i)\,ds.

The two transverse labels need only be constant on each connected line.
One can use geographic launch coordinates and trace the real field, rather
than assume that geographic or magnetic longitude stays constant. The
full magnetic rate enters, including its curl-free contribution. Mapping
Cartesian E components unchanged would not implement this equation.
If the background or chart moves, the fixed-chart formula is insufficient:
the appropriate motional electric field must be included.

``scripts/tools/check_igrf_mapping.py`` independently tests this equation
on the full 2020 IGRF through degree and order 13. It does not call the
dipole geometry or infer apex coordinates. It traces both polarities by
arc length, through closed-line apices without dividing by Br. Neighbouring
traces supply transverse derivatives. Cartesian positions use IGRF
reference radii, magnetic fields use 30 microtesla, and time uses seconds;
the following verification formulas are in these normalized units.

Write the harmonic background as :math:`\mathbf B_0=\sum_n\mathbf B_n`
with :math:`\mathbf B_n=-\nabla V_n`. Two analytic rates are

.. math::

   \dot{\mathbf b}_c=\sum_n{\mathbf x\times\mathbf B_n\over n},
   \quad \mathbf E_{*,c}=-\mathbf x\sum_n{V_n\over n},
   \qquad
   \dot{\mathbf b}_p=\mathbf c,
   \quad \mathbf E_{*,p}=-\tfrac12\mathbf c\times\mathbf x.

Homogeneity and the potential-field identities imply
:math:`\nabla\times\dot{\mathbf b}_c=\mathbf B_0`,
:math:`\nabla\cdot\dot{\mathbf b}_{c,p}=0`, and
:math:`\nabla\times\mathbf E_{*,c,p}=-\dot{\mathbf b}_{c,p}`.
The current mode has zero radial trace on every sphere and changes the
field-aligned current with a spatially constant alpha rate. The potential
mode instead tests changing normal field; it is **not** a fixed-outer-Br
MAGE boundary condition.

An independent ideal electric field is constructed by integrating

.. math::

   {d\Phi\over ds}=\mathbf E_*\cdot{d\mathbf x\over ds},
   \qquad \Phi\big|_{\mathrm{start}}=0,
   \qquad \mathbf E=\mathbf E_*-\nabla\Phi.

Then :math:`\mathbf E\cdot\mathbf B_0=0` and subtracting the gradient
does not change the curl. Differentiating these scalar line integrals
gives endpoint E independently of the magnetic ribbon quadrature. Thus
the expected result is not calculated with the operator being tested.
Tests compare the background against ppigrf and independently differentiate
the analytic fields in Cartesian space to check Ampere, divergence and
Faraday. These local checks have errors around 1e-12 in normalized units.

The reproducible survey uses geographic launch latitudes +/-20 and
+/-60 degrees at longitudes 0, 90 and 210 degrees, between 6500 km and
1.5 IGRF reference radii. All twelve paths retain their connectivity under
transverse refinement. Halving the angular derivative step from 1e-3 to
5e-4 to 2.5e-4 radians reduces endpoint-E error by approximately four.
At the finest step, the maximum relative errors are 1.05e-6 for the
FAC mode and 2.46e-7 for the potential mode. These are errors for the
specified manufactured fields and paths, not global error bounds.
Doubling Gauss quadrature from 32 to 64 and tightening trace tolerance
from 2e-12 to 5e-13 changes the reported relative errors by less than
6e-10; transverse differentiation sets the measured convergence rate.

.. code-block:: bash

   python -m scripts.tools.check_igrf_mapping --output igrf_mapping.json
   python -m scripts.tools.check_igrf_mapping --quadrature-order 64 \
       --trace-rtol 5e-13 --output igrf_mapping_refined.json

The existing LinearMaps also pass NumPy/JAX, frame-rotation and path-reversal
checks with this traced geometry. No IGRF-specific mapping object was needed.

**Scope:** this verifies inductive mapping in a realistic, non-axisymmetric
background, including both a force-free current rate and a potential rate.
It does not impose arbitrary ionospheric Ohm laws or the outgoing Alfvén
law on those manufactured fields. A complete IGRF model still needs a
magnetic reconstruction with compatible boundary data, simultaneous
endpoint closure, spatial convergence and an appropriate slow timescale.
The MAGE current-space convergence issue is not resolved by this check;
general curved ``Simulation`` remains disabled. Curvature itself is not
an objection to Faraday mapping, but passing the identity is not a proof
of the complete model.

Current-potential reconstruction experiment
--------------------------------------------

``scripts/tools/check_current_potential.py`` tests a compatible smooth
dipole family before introducing another general magnetic representation.
For :math:`\mathbf B_0=\nabla\psi\times\nabla\phi`, choose

.. math::

   F_\psi=\mu_0\alpha,\qquad
   \mathbf b_*=F\nabla\phi,\qquad
   \mathbf b=\mathbf b_*-\nabla\chi,
   \qquad\Delta\chi=\nabla\cdot\mathbf b_*.

The particular field has exactly the desired curl. The scalar correction
removes its divergence without changing that curl. Homogeneous regular and
irregular solid harmonics impose zero normal magnetic field on both spheres.
This is a magnetic reconstruction, not a new exterior fluid state.

The experiment uses :math:`f=a\sin^2\theta/r`,
:math:`\alpha\propto f^{|m|/2+k}\cos(m\phi)` or its sine phase, with integer
:math:`k\ge0`. The angular Poisson source is finite-bandwidth; each radial
source has an analytic particular solution. When its power resonates with
the degree, the solution uses the exact radial logarithm, not a shifted
denominator. This logarithm is smooth for :math:`r\ge a>0`; it is unrelated
to the singular sheet-footprint logarithm discussed above.

Independent tests verify Ampere, divergence, both normal traces and the
resonant identity, including comparisons with the independently derived
symbolic non-axisymmetric fields. Both array backends and batched/adjoint
map applications are exercised.

For seven smooth modes and 512 evaluation points, one local CPU run took
about 5 ms to assemble the candidate field map, versus 36 ms for the
64-cell reconstruction. The cell method's non-axisymmetric field errors
were 0.33--3.10% with eight cells and 0.005--0.042% with 64 cells. The
constant-alpha axisymmetric mode was already exact. Equal-layout dense
application took about 18 microseconds for either method: this experiment
shows a setup/accuracy benefit, not a general time-stepping speedup.

.. code-block:: bash

   python -m scripts.tools.check_current_potential --cells 8 16 32 64

This smooth family shares alpha between both hemispheres. It does **not**
represent independent cap currents, a separating current sheet, or general
IGRF field-line charts. It therefore remains an experiment, not a replacement
for ``DipoleGap`` or a new selectable simulation approximation. Extending
the current-function construction must address chart matching, pole
regularity and current balance explicitly, without narrowing the allowed
current space or silently adding exterior coupling.

.. _gap-junction-reconstruction:

Longitude-dependent junction reconstruction
--------------------------------------------

The same diagnostic now also constructs a separating sheet with
longitude dependence. This is a magnetic reconstruction experiment,
**not a new evolution option**. For a cosine mode, let

.. math::

   F=a\beta H(f-f_c)\cos(m\varphi),\qquad
   f=\frac{a\sin^2\theta}{r},\quad f_c=\frac aR,
   \qquad \mathbf b_*=F\nabla\varphi.

Its sheet curl is exactly field aligned, but for :math:`m\ne0` its
divergence is not zero:

.. math::

   \nabla\times\mathbf b_*=
      \frac{a^2\beta}{\mathcal M}\delta(f-f_c)
      \cos(m\varphi)\mathbf B_0,
   \qquad
   \nabla\cdot\mathbf b_*=
      -\frac{ma\beta}{r^2\sin^2\theta}
       H(f-f_c)\sin(m\varphi).

Solve :math:`\Delta\chi=\nabla\cdot\mathbf b_*` with
:math:`\partial_r\chi=0` at a and R, then set
:math:`\mathbf b=\mathbf b_*-\nabla\chi`. The curl and the tangential
jump are unchanged. The gradient correction is continuous through the
interior sheet; its normal derivative does not add a magnetic monopole
sheet. The axisymmetric limit needs no correction and agrees with the
earlier exact junction mode.

``junction_current_field_operator`` constructs the correction using a
scalar Neumann Green function on the spherical shell. For dimensionless
radius :math:`\rho=r/a`, each nonzero degree obeys

.. math::

   (\rho^2 h_n')'-n(n+1)h_n=s_n(\rho),
   \qquad h_n'(1)=h_n'(R/a)=0.

The implementation uses bounded ratios of regular and irregular solid
harmonics, not a shifted denominator or a pseudoinverse. Radial quadrature
is split at the evaluation radius. The substitution
:math:`c=\sqrt{1-r/R}` resolves the square-root endpoint of the closed
band. Angular quadrature follows its exact edges. Neither delta-function
current nor its width is inferred from point samples. Setup produces an
ordinary LinearMap; batched, adjoint and JAX-compiled application need no
new state object or exterior solver.

There is an important upper-boundary distinction. The raw sheet field
vanishes almost everywhere at R, but its divergence correction produces a
nonzero :math:`\mathbf b_t=-\nabla_S\chi`. This is a surface gradient,
so it carries zero surface curl and **zero scalar FAC/voltage work**:

.. math::

   \int_{S_R}\nabla_S V\cdot
       (\widehat{\mathbf r}\times\mathbf b_t)\,dS=0.

The actual Alfvén current-moment operator reproduces this cancellation.
It would be incorrect either to erase this magnetic field or to infer
radiative damping merely because it is nonzero. This statement concerns
the fixed-normal, scalar shear load, not a complete vector MHD boundary.

**The finite representation still has a measured defect.** Only the
Poisson source is SH-truncated, so
:math:`\nabla\cdot\mathbf b_N=(I-P_N)\nabla\cdot\mathbf b_*`.
Independent finite differences verify this identity; preserving the
current sheet exactly does not make a finite SH correction solenoidal.
On :math:`r=1.4a` with :math:`R=2a`, the whole-sphere relative L2 divergence
residuals and successive magnetic-field changes are:

.. list-table:: Junction reconstruction refinement, m=1 / m=2
   :header-rows: 1

   * - Maximum degree
     - Divergence / raw-source norm
     - Field change / current field norm
   * - 8
     - 29.09% / 27.05%
     - Not compared
   * - 16
     - 21.87% / 21.73%
     - 1.91% / 4.00%
   * - 32
     - 15.46% / 15.46%
     - 0.79% / 1.78%
   * - 64
     - 10.93% / 10.94%
     - 0.28% / 0.66%

The divergence norm is relative to the uncorrected field's divergence,
not to B (which has different units). Field changes are not errors against
an exact field. The divergence tail is obtained independently by Parseval's
identity; increasing radial quadrature does not remove it. Reproduce with

.. code-block:: bash

   python -m scripts.tools.check_current_potential \
       --junction-degrees 8 16 32 64 --quadrature-order 64

Consequently this simple truncation has **not** been installed as the
general gap magnetic space. Better treatment of the scalar correction's
interface regularity is still needed before evolving these modes with
local Maxwell consistency. This smooth-global-primitive experiment does
not include independent cap-current charts, unlike ``DipoleCurrentBasis``;
the smooth primitive plus junction modes alone is not a complete
parameterization of all admissible segment currents. No current
balance constraint beyond the physical global balance should be introduced
merely to make that incomplete representation fit.

.. _gap-harmonic-junction:

A harmonic interface representation
-------------------------------------

``pynamit.simulation.electrodynamics.dipole_junction`` addresses the preceding
volume-divergence defect by keeping the interface geometry in the Green
integral. It does not truncate the angular Poisson source. In each
current-free region the field is a magnetic-potential gradient; the
**jump between regions**, not a volume magnetic source, carries the sheet
current. This does not assume that the entire gap is current-free.

Let :math:`\Gamma` be :math:`r=R\sin^2\theta`, with its normal pointing
from the caps into the closed-line volume. For a cosine current mode set
:math:`S=a\beta\sin(m\varphi)/m`; for a sine current mode use
:math:`S=-a\beta\cos(m\varphi)/m`. With the usual convention
:math:`\mathbf b=-\nabla V_m`, prescribe :math:`[V_m]=-S` and continuity
of its normal derivative. The magnetic potential has units T m, not volts.
The positive shell Neumann Green function K gives

.. math::

   -\Delta_x K(x,y)=\delta(x-y)-\frac1{|\Omega|},\qquad
   \partial_{r_x}K=0\quad\text{at }a,R,

   V_m(x)=-\int_\Gamma S(y)\,\partial_{n_y}K(x,y)\,dS_y,
   \qquad \mathbf b(x)=-\nabla V_m(x).

Only :math:`m\ne0` is used here, so the constant Neumann gauge has no
effect. The existing elementary toroidal field handles m=0. The usual
double-layer jump yields

.. math::

   [\mathbf b_t]=\nabla_\Gamma S,
   \qquad [b_n]=0,
   \qquad \mu_0\mathbf K_\Gamma=\mathbf n\times\nabla_\Gamma S.

S is constant along the junction's dipole lines, so this sheet current is
field aligned. Off the sheet both curl and divergence vanish. The Green
condition supplies zero normal field on both spheres, without adding a
second magnetic boundary law.

The implementation expands the previously derived radial Green factor
:math:`1/(1-U^{-2n-1})`, :math:`U=R/a`, in successive reflections. The
degree factors :math:`(n+1)/n` and :math:`n/(n+1)` become Kelvin point and
line images. A symbolic test verifies this series against the radial
Neumann Green function. Image sources lie outside the gap: they implement
the stated boundary condition and are **not exterior dynamical states**.

Longitude is integrated analytically. If squared distance is
:math:`A-C\cos\varphi`, then

.. math::

   I_m^{(1)}=\frac1{2\pi}\int_0^{2\pi}
       \frac{\cos(m\varphi)}{\sqrt{A-C\cos\varphi}}\,d\varphi
       =\frac{\sqrt2}{\pi\sqrt C}Q_{m-1/2}(A/C),

   I_m^{(3)}=-2\partial_A I_m^{(1)},\qquad
   I_m^{(5)}=\frac43\partial_A^2 I_m^{(1)}.

The Legendre ODE gives these derivatives, and the positive
`hypergeometric representation of Q <https://dlmf.nist.gov/14.3.E7>`_
avoids unstable forward recurrence for distant images. Independent direct
azimuthal quadrature checks both differentiated kernels, including near
a source ring and the analytic polar limit. SciPy and JAX supply the same
special function; pure array operations and contractions use the selected
backend. Application is an ordinary precomputed LinearMap with batches,
adjoints and JIT support.
Construction with JAX's general hypergeometric routine remains expensive
for large evaluation arrays. This prototype establishes the compatible
magnetic representation; it is not yet a scalable setup algorithm.

For finite surface quadrature, the sources are rings on the **actual**
interface. The reconstructed field remains harmonic away from it, but
the continuous current jump must be recovered by quadrature refinement.
This is different from claiming an exact jump at an arbitrarily close
probe with fixed quadrature. Source-surface order, image-line order and
reflection count control distinct numerical errors; none specifies a
physical current-sheet width or adds damping.
The finite ring sum is an off-interface quadrature rule, **not** itself
an admissible finite-energy magnetic basis: isolated dipole rings are
singular. Energy assembly must integrate the continuous layer with proper
singular quadrature or the projection identity below, rather than squaring
the finite ring sum and treating its volume integral as magnetic energy.

The independent checks give:

* Off-sheet dimensionless curl and divergence residuals of approximately
  :math:`3\times10^{-10}` and :math:`4\times10^{-11}` in the tested probes,
  even with coarse source quadrature. These check magnetic identities,
  not the accuracy of every field value near the interface.
* Normal-field errors below :math:`10^{-11}` per unit magnetic amplitude
  at the tested boundary points with twelve reflections. Their refinement
  is checked separately from the interface integral.
* At :math:`r=1.4a`, reducing the one-sided probe separation from 40 to 20
  to 10 milliradians, while using 256, 512 and 1024 source nodes, reduces
  the jump error from 0.0358 to 0.0184 to 0.00932 per unit amplitude.
  Extrapolation of the **diagnostic**, not the field evaluator, reduces
  that error from 0.00100 to 0.000260, consistent with second order.
  The limiting jump gives the independently specified field-aligned
  current, including the vanishing normal jump.
* Composing the field with the existing ribbon induction operator and
  independently differentiating its E gives all three Faraday components
  to about :math:`3\times10^{-9}` per unit magnetic rate in a cap/apex
  test. It also satisfies :math:`E\cdot B_0=0`. The starting sheet E is zero,
  consistent with fixed normal B; no repair of the transverse Faraday
  component is performed.

Reproduce the checks on both backends with

.. code-block:: bash

   pytest -q tests/test_current_potential.py \
       -k 'double_layer or coulomb_fourier' \
       --backend numpy --backend jax --data-source fallback

The expensive one-sided refinement and finite-difference volume audit run
once on NumPy. JAX is checked independently for the Fourier kernel,
off-sheet magnetic identities, boundary convergence, equivalence of field
values, and LinearMap operations. These checks avoid duplicating the
slowest quadrature study in the ordinary suite.

Continuous-layer energy and coupled evolution
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The Fourier junction amplitudes now enter the same ``DipoleGap`` state as
the regular current and normal-field coordinates. No separate time solver
or exterior state is required. In the continuous limit, writing
``b = b_star - grad(chi)`` gives

.. math::

   \int_V |\mathbf b|^2\,dV
     =\int_V\mathbf b_*\cdot\mathbf b\,dV
     =\int_V|\mathbf b_*|^2\,dV-\int_V|\nabla\chi|^2\,dV.

For any solenoidal regular-current field v with zero normal trace,

.. math::

   \int_V\mathbf v\cdot\mathbf b\,dV
     =\int_V\mathbf v\cdot\mathbf b_*\,dV.

The regular-current/sheet cross identity also holds for the canonical
finite representation above: its omitted angular-gradient tail is
orthogonal to the regular field when the junction poloidal basis contains
all regular poloidal modes. Cross energy with normal-field potentials
vanishes. Fourier orthogonality makes the sheet self-energy diagonal;
its exact toroidal part and retained poloidal part converge from below.
Independent volume quadrature checks the energy of the evaluated field.
There is no fitted energy, regularization or physical sheet width.

For connected volume-current coordinates the production assembly uses
the common field Gram in :ref:`gap-common-energy-quadrature`, including
its mixed sheet/volume columns. The identities above remain useful
independent checks, but evaluating their self and mixed terms on separate
coarse quadratures can violate the Schwarz inequality numerically when
fields nearly cancel. The shared positive quadrature avoids that mismatch
without changing the field space.

The canonical field is identical at every evaluation radius. The
double-layer evaluator is now only an independent reference away from
the sheet and its boundary contacts. Fixed source/image quadrature can
be severely inaccurate near those contacts even if local divergence
and curl identities pass. It must not be used there as an unqualified
reference. It still rejects unsupported on-sheet singular traces.

The canonical analytic field's two one-sided limits supply the physical
sheet current. Its ordinary point evaluator does not define a unique
on-sheet trace; region classification at machine precision is not a
replacement for selecting a mathematical side.
Independent cap and closed-current coordinates already exist in
``DipoleCurrentBasis``. General spatial convergence remains open: local
identities and an accurate energy metric do not certify a complete
MAGE history or enable a general curved ``Simulation`` option.

.. _gap-coupled-closure:

Closing the derivative and mapping equations together
------------------------------------------------------

The upper load is part of the evolution problem, not just a comparison
after reconstructing E. Immediately above the sheet, Faraday requires

.. math::

   \partial_r(rE_\theta)=\partial_\theta E_r-r\dot b_\varphi,
   \qquad
   \partial_r(rE_\varphi)=\frac{\partial_\varphi E_r}{\sin\theta}
                          +r\dot b_\theta.

Sheet Faraday fixes the normal-field rate. The gap reconstruction and
the other endpoint's law fix the remaining magnetic rates and hence these
normal derivatives. They must not be prescribed independently. The ribbon
equations are their field-line integral with :math:`E\cdot B_0=0`, not an
additional constitutive law. No :math:`\partial_r E_r` occurs in the curl.

``tests/test_gap_closure.py`` supplies an independent, smooth, driven
two-state example in a centered dipole gap. Both magnetic states and their
rates can be nonzero. Let :math:`a=R_I`, :math:`R=R_M`,
:math:`D=1-(a/R)^3`, and

.. math::

   c(r)=\frac{(a/r)^3-(a/R)^3}{D}.

The magnetic field and its compatible ideal electric field are

.. math::

   b_r=q c(r)\cos\theta,\qquad
   b_\theta=q\frac{(a/r)^3/2+(a/R)^3}{D}\sin\theta,\qquad
   b_\varphi=\frac{\beta}{2}(a/r)^3\sin^3\theta,

   E_r=-\frac{a^3\dot\beta}{2r^2}\sin^2\theta\cos\theta,\qquad
   E_\theta=\frac{a^3\dot\beta}{r^2}\sin\theta\cos^2\theta,\qquad
   E_\varphi=-\frac{r\dot q}{2}c(r)\sin\theta.

The q part is potential in the gap and has the usual regular potential
continuation below the sheet. The current part has
:math:`\alpha=\beta a^3\sin^2\theta/(\mu_0\mathcal M r)`, constant along
each dipole line, and zero normal trace on both spheres. Independent
symbolic derivatives verify divergence, Ampere, ideality, all three
Faraday components, the two normal-derivative equations and both magnetic
normal traces. Numerical tests also difference E off-grid, including at
an apex, without using the induction operator as the expected answer.

For constant upper mass density write
:math:`v_A=v_0\sqrt{1+3\mu^2}`, :math:`\mu=\cos\theta`. The two
dimensionless upper voltage functions needed by this example are

.. math::

   V_1=\mu^3/3,\qquad
   V_2=\operatorname{sgn}(\mu)(\mu^2/2-\mu^4/4).

V1 supplies the inductive endpoint field. V2 supplies the outgoing
response to beta: :math:`E_{\theta,\mathrm{out}}=2v_0|\mu|b_\varphi`.
Both have finite Alfvén energy; V2 is C1 at grazing and is **not** a finite
SH expansion. Their gradients enter the existing boundary factory as an
ordinary LinearMap, without a new basis class. The required incoming
voltage coefficients follow directly from these physical fields:

.. math::

   \chi_1=a^3\dot\beta/R,\qquad
   \chi_2=-v_0a^3\beta/R^2.

The prescribed sheet forcing is
:math:`E_f=E_{I,\mathrm{exact}}-\mathcal R K_{\mathrm{exact}}`, where
:math:`\mathcal R` is the sheet resistance operator. The test uses the
exact current, not the numerical residual, to define that forcing.
The energy metric is independently integrated, with diagonal entries

.. math::

   H_{qq}=\frac{2\pi a^3}{\mu_0D},\qquad
   H_{\beta\beta}=\frac{16\pi a^3D}{105\mu_0}.

The production magnetic-work and Alfvén factories recover the prescribed
q/beta rate to rounding accuracy on NumPy and JAX, with both background
polarities and nonzero Hall resistance. Removing the incoming drive
changes the rate. The computed upper voltage and the reconstructed
other-end E also agree with the independent solution, on cap segments
and closed lines crossing the apex. Thus the upper load actually closes
the same induction problem; it is not an unused post-processing check.

The test then replaces the exact current field by the actual DipoleGap
segment-current space. It holds SH degree 8, the two voltage functions
and the analytic forcing fixed, refining only the piecewise constant
approximation of alpha. Independent whole-sphere, area-weighted magnetic
rate errors are:

.. list-table:: Relative magnetic-rate RMS error for the smooth driven case
   :header-rows: 1

   * - Flux bins per region
     - Sheet, r=a
     - Interior, r=1.4a
     - Upper boundary, r=2a
   * - 3
     - 2.906%
     - 5.424%
     - 8.155%
   * - 6
     - 0.728%
     - 1.358%
     - 2.035%
   * - 12
     - 0.181%
     - 0.341%
     - 0.509%

The approximately second-order convergence is a consistency check against
an exact solution, not just a residual of the assembled system. Reproduce
both the exact-space and segment-space checks with

.. code-block:: bash

   pytest -q tests/test_gap_closure.py --backend numpy --backend jax \
       --data-source fallback

**Scope:** this is a specially forced smooth history. It demonstrates
simultaneous closure and distinguishes finite-space error from a missing
upper-boundary term. It does not make two current/voltage functions a
complete space for arbitrary forcing, verify the non-axisymmetric
extension, or resolve the absorbing junction's singular evolution.
No production boundary law, smoothing, extra evolving state or fitted
derivative correction was introduced to make the tests pass.

.. _gap-boundary-first:

Boundary-first induction and an unpaired grazing current
--------------------------------------------------------

Merely rewriting the existing normal rows as surface Faraday would retain
the same finite moment equations. A more independent test is possible in
axisymmetry. ``scripts/tools/check_axisymmetric_induction.py`` determines
the magnetic **rate** directly from the actual boundary electric fields,
without the magnetic-work evolution solve or a current-basis projection.

With :math:`\psi=M\sin^2\theta/r`, write

.. math::

   \mathbf b=\mathbf b_P+{F\over r\sin\theta}\widehat\varphi,
   \qquad \mathbf E=-\Omega\nabla\psi+E_\varphi\widehat\varphi.

Surface Faraday supplies both normal rates. Their solid-harmonic
continuation gives the potential rate throughout the gap and its
azimuthal electric field. The actual boundary E_phi is projected by
integration by parts, not differentiated numerically or replaced by an
unreported fit. Any unrepresented boundary remainder must still converge.
For each connected segment, the other components follow from

.. math::

   \mathcal J\dot F=\Omega_+-\Omega_-,\qquad
   \mathcal J={r_{\rm eq}^2\over M}(\mu_- -\mu_+),\qquad
   \Omega(r,\theta)=\Omega_-+
      {r_{\rm eq}^2\over M}(\mu_- -\cos\theta)\dot F.

The signs follow the chosen path, including southern cap paths opposed
to B0. Closed lines use both ionospheres; cap lines use the sheet and
upper law. The evaluator preserves the full ideal E, has no new electric
state, and does not divide by Br at the apex. It checks both dipole
polarities, batched inputs, local three-component Faraday and an
independent volume-plus-lower-field energy balance. A prescribed parallel
electric field is rejected, not projected away. These are off-interface
and controlled-energy tests, not a general weak-solution theorem.

A simple example distinguishes current-space completeness from normal
resolution. Start with magnetic-potential traces
:math:`u=u_1\cos\theta`, :math:`v=0`, and F=0, with uniform positive
Pedersen and nonzero Hall resistance. Then

.. math::

   K_\varphi={u_1\sin\theta\over\mu_0},\qquad
   \dot q_I=-{2\eta_Pu_1\over\mu_0a}\cos\theta,\qquad
   \dot q_M=0.

These normal rates are **exactly degree one**. The upper tangential B
vanishes, so the homogeneous full impedance gives E_M=0. For positive M,
the actual sheet tensor gives

.. math::

   \Omega_I=-{a^2\eta_Hu_1\over
                     \mu_0M\sqrt{1+3\cos^2\theta_I}}.

At :math:`f_c=a/R`, let :math:`c=\sqrt{1-a/R}`. The northern and southern
cap paths have opposite signed inductances. Their limiting rates obey

.. math::

   \dot F_{N,c}-\dot F_{S,c}
       ={2\eta_Hu_1 f_c^2\over\mu_0c\sqrt{1+3c^2}}\ne0.

The old finite space cannot represent this trace: its integrable cap
currents have equal flux integrals, and the paired junction changes only
the closed-band primitive. This is **not** a violation of total current
balance. That balance includes separating sheets and, in their grazing
limit, a line contribution to the upper normal-current trace. Enforcing
balance of the integrable volume current alone excludes an explicit
representation of that contribution. Such a field may still be
approached in magnetic energy by increasingly concentrated volume modes;
the counterexample does not prove universal Galerkin nonconvergence.

The experimental additional field uses just one magnetic coordinate:

.. math::

   F_g=a\beta_g {f\over f_c}\operatorname{sgn}(\cos\theta)
                    \mathbf 1_{f<f_c}.

It has opposite separating half-sheets and a jump in upper b_phi. Its
curl is field-aligned inside the open gap, including the sheet currents,
and its magnetic divergence is zero. Total integrated radial current
balances once the sheets/limiting line are included. There is no finite
pointwise upper j_r at the grazing line; its weak normal trace must not
be confused with a regular alpha times Br there. Its magnetic energy and
local-load work are finite. Independently integrating its field gives

.. math::

   H_{gg}={8\pi a^2R\over3\mu_0}{c^2\over1+c},\qquad
   U_g={1\over2}H_{gg}\beta_g^2.

The cross energy with existing axisymmetric currents is retained. A
Hall-free example with this unpaired trace also has an exact finite-time
decay satisfying the sheet law and full local upper load. This does not
establish arbitrary Hall-coupled evolution: its poloidal field must also
develop compatible electric traces at the footprints.

The audit uses a=6.5 Mm, R=13 Mm, u1=0.4 nT, eta_P=0.1 ohm and
eta_H=0.06 ohm. It compares the boundary-determined torsional rate with
magnetic reconstructions, using the exact volume-energy norm. These are
full-rank QR **reconstruction diagnostics**, not equation-residual fits
or regularization in an evolution model. Errors use a separate evaluation
quadrature. One additional coordinate gives:

.. list-table:: Relative magnetic-rate energy-norm error
   :header-rows: 1

   * - Current polynomial degree
     - Paired junction
     - With unpaired grazing contribution
   * - 2
     - 1.1071e-1
     - 3.6318e-3
   * - 4
     - 5.4119e-2
     - 7.6131e-5
   * - 8
     - 2.0543e-2
     - 2.1250e-8
   * - 16
     - 6.5997e-3
     - 1.7620e-14
   * - 32
     - 1.8966e-3
     - 1.4231e-15

Doubling the fitting quadrature from 128 to 256 preserves the degree
4/8/16 errors to about 1e-14 absolute. The required grazing F-rate
difference is 8.541150521e-6 T m/s; every old finite space gives zero,
while the enriched degree-16 reconstruction recovers it to about 2e-12
relative. Symbolic algebra derives the mismatch independently from the
sheet tensor and signed ribbon inductance.

Reproduce the controlled comparison with:

.. code-block:: bash

   python -m scripts.tools.check_axisymmetric_induction \
       --degrees 2 4 8 16 32 --quadrature-order 128 \
       --output /tmp/axisymmetric-boundary-first.json

``check_mage_reconstruction --grazing-order 0`` incorporates this
one axisymmetric mode in the existing experimental field, cross energy,
loads, footprint jump and saved evolution. It does not change the MAGE
reference or the impedance. It is not a complete longitude-dependent
half-sheet space or an enabled production model. The native diagnostic
must still pass local Faraday, both ribbon components, interface
transmission and independent resolution tests; this controlled rate
improvement is not a certificate for its trajectories.

The fixed native input was replayed with the same regional trace degree
12, continuation 768, current degree 48, current-field degree 384, outer
degree 96 and energy cutoff 32768 as the earlier comparison. Adding the
grazing coordinate changes 853 states to 854. Maximum unforced Udot/U
remains -0.0187722/s. The changed-conductance trajectory differs by
5.69e-6 in the peak-normalized magnetic-energy norm, but the cap ribbon
error remains 4.603 microV/m, about **100.88% of the required inductive
change**. The closed error remains 0.008791 relative. Footprint electric
jumps also remain unresolved. Thus this mode does not explain or repair
the dominant native residual at that resolution. No revised acceptance
threshold, damping, input refit or production enablement follows from
the controlled improvement.

Reproduce that specific native comparison by adding
``--grazing-order 0`` to the regional degree-12 reconstruction
command, retaining every other input and resolution. The arrays and
report record the flag; all field and energy evaluations include the
new coordinate, including its off-diagonal cross terms.

.. _gap-grazing-fourier:

Independent terminating half-sheets with longitude dependence
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The remaining native error is not predominantly axisymmetric. Separating
the final correction into m=0 and m=1 gives closed-endpoint radial-Faraday
RMS errors of about 5.4e-17 T/s in m=0, but 1.77e-13 and 1.36e-13 T/s in
m=1. This comparison holds the saved history, geometry and boundary laws
fixed. Extending the inner normal continuation from degree 768 to 6144
barely changes those errors. Consequently the axisymmetric enrichment
alone and a larger normal evaluator cannot repair this failure.

``scripts/tools/check_grazing_current.py`` extends the independent
half-sheet construction to each signed Fourier phase. For one phase h_m,
put

.. math::

   F_g=a\beta_m h_m(\varphi)(f/f_c)^{1+|m|/2}
       \operatorname{sgn}(\cos\theta)\,\mathbf1_{f<f_c},\qquad
   \mathbf b_*=F_g\nabla\varphi.

The polar factor makes the axis regular. Away from the separating sheets,
curl(b_star) is parallel to B0. Its distributional sheet curl is also
parallel to B0. The two half-sheets have independent terminating traces
when combined with the existing paired sheet. As in the axisymmetric
case, the limiting upper normal current includes a grazing-line
contribution; it is not everywhere an ordinary finite alpha*B0r.

For nonzero m, div(b_star) is not zero. The canonical reconstruction uses
the exact angular toroidal part and the same retained SH space for the
angular and radial Poisson corrections. Thus magnetic divergence and
both zero normal boundary traces hold at finite degree. The remaining
horizontal curl defect is explicitly an angular-resolution error. The
source latitude moments are integrated analytically from the associated
Legendre equation; n+abs(m) is odd, complementary to the paired sheet's
even parity. The shell Neumann Green integral has an independently
specified radial quadrature. No width, smoothing or extra exterior
parameter has entered.

``--grazing-order 1`` adds three magnetic amplitudes (cos0, cos1, sin1).
The current energy is assembled as one common positive Gram, including
all volume/paired-sheet/independent-sheet cross terms. The field used in
boundary work and diagnostic reconstruction is the same field. Independent
tests on NumPy and JAX check cap moments, surface divergence, sheet jumps,
normal traces, volume divergence, curl refinement and full-field magnetic
energy. The m=0 limit also agrees with the separate analytic energy and
field formulas.

The unchanged native input and load give:

.. list-table:: Native correction; each error divided by its inductive signal
   :header-rows: 1

   * - Regional trace degree and space
     - Cap ribbon error
     - Closed ribbon error
     - Footprint E_phi jump RMS (north/south)
   * - 24, paired sheets only
     - 1.436%
     - 0.1001%
     - 77.90 / 77.90 microV/m
   * - 24, including m=0,1 independent half-sheets
     - 0.1873%
     - 0.1001%
     - 0.1440 / 0.1291 microV/m
   * - 48, same half-sheets and exact footprint continuity
     - 0.1563%
     - 0.07326%
     - Below 5e-18 V/m

The last row retains current degree 48, current-field degree 384, normal
continuation 768, outer trace degree 96 and energy cutoff 32768. Its
unforced maximum Udot/U remains -0.0187724/s. Nevertheless, its local
radial-Faraday errors on the two closed endpoints remain approximately
48% and 70%. Those results do **not** validate a complete native model.
The current-field reconstruction must be refined independently of the
evolving trace/current coordinates. The degree-48 energy's unresolved
worst-direction high-SH tail also remains an acceptance limitation; a
stable trajectory is not a bound on that tail.

The high-degree trial also reveals a purely numerical scaling problem.
For H=L L^T, the experiment now solves and evolves in z=L^T x:

.. math::

   \dot z=(L^{-1}W L^{-T})z+L^{-1}F,\qquad U=\tfrac12 z^Tz.

This retains every coordinate and eigenmode. It does not use a
pseudoinverse, singular-value truncation, damping, or a changed equation.
In the degree-48 trial the work matrix condition number changes from
4.49e15 to 1.70e5. The mapped-back history differs from the old solve by
1.51e-10 in the peak-normalized magnetic-energy norm. Saved fields and
operators still use the documented physical magnetic coordinates.

Finally, high-degree evaluation no longer relies on multiplying tiny
unnormalized Legendre values by overflowing factors. Kompe now keeps
the internal values and derivatives Schmidt-normalized throughout,
with independent degree-4096 and polar-limit tests. The regional energy
audit reuses that recurrence instead of maintaining a separate one.
The installed SciPy angular evaluator itself produces nonfinite results
at high degree; this provider error is reported explicitly, without an
automatic algorithm fallback. The convergence study uses the internal
recurrence. These numerical fixes permit further refinement; they do
not by themselves certify the physical closure.

.. _gap-boundary-asymptotics:

Analytic boundary tails: differentiating a singular field
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The native-sector pointwise error has substantial cancellation: individual
terms in curl(E) can be about a hundred times the final inductive signal.
It is not repaired by increasing normal continuation alone or by choosing
a more favourable finite-difference step. The main slowly converging terms
come from the current-field reconstruction, not an omitted Faraday term.

There is a local derivation of those terms. Near an inner footprint define

.. math::

   x=\theta-\theta_h,\qquad y=(r-a)/a,\qquad
   k=\tfrac12\tan\theta_h.

The separating surface is :math:`x=ky+O(x^2+y^2)`. For the local primitive
:math:`\mathbf b_*=F\nabla\varphi`, let
:math:`S=\operatorname{div}_\Omega\mathbf b_*` and write the curl-free
boundary potential as :math:`p=\psi-\chi/a`. Here psi is the angular
Helmholtz potential and chi is the zero-normal Neumann correction. A
Fourier transform in x of the Neumann half-plane Green integral gives

.. math::

   \widehat{(\chi/a)_{xx}}(\xi)
      =\frac{\widehat S(\xi)}{1+i k\,\operatorname{sgn}\xi},\qquad
   p_{xx}=\frac{k^2S-k\mathcal H S}{1+k^2},

where the Hilbert transform has multiplier :math:`-i\operatorname{sgn}\xi`.
No measured coefficient or native residual is fitted in this relation.
The two relevant source behaviours are:

* A separating sheet has a step in S. Since
  :math:`\mathcal H H(x)=\log|x|/\pi` up to a smooth part, p contains
  :math:`x^2H(x)` and :math:`x^2\log|x|`.
* An integrable cap current :math:`\alpha\propto P(u)/u` gives a square-root
  cusp in F, hence in S. Its p contains cap- and closed-side
  :math:`x_+^{5/2}` terms. Their amplitudes follow from P(0).

Curvature and higher source terms remain in the remainder. At the outer
grazing circle the contact is parabolic, not this wedge. Its leading
independent-sheet angular potential is instead

.. math::

   p_{M,\mathrm{sing}}=
      \frac{a\beta_m}{2R}\,h'_m(\varphi)
      \sin^{|m|}\theta\,\mu|\mu|,\qquad \mu=\cos\theta.

``scripts/tools/check_current_boundary.py`` evaluates these known
potentials and their SH coefficients. For example, the inner boundary
field uses

.. math::

   \mathbf b_{t,\mathrm{eval}}
      =\mathbf b_{t,N}
        +\nabla_\Omega(p_{\mathrm{sing}}-\Pi_Np_{\mathrm{sing}}).

This leaves every retained coefficient unchanged. It adds no state,
width, damping, SVD cutoff or physical smoothing. Split independent
quadrature tests check both the logarithmic/fractional moments and the
zero projection of the added gradient onto the retained vector space.
Independent radial Green coefficients converge to the derived sheet,
cap and grazing tails on both NumPy and JAX. The remainder must still
converge; this is not a claim of exact field reconstruction at finite N.

The degree-96 native trace-space experiment illustrates the difference.
With current-boundary degree 1536, its unchanged saved history has
closed-endpoint pointwise errors of approximately 27% and 35%. Evaluating
the derived inner sheet and cap tails reduces them to 0.30% and 0.42%.
Reassembling boundary work and evolving with this evaluation gives about
1.1% and 1.8%, so the fixed-history result is **not** a completed evolution
validation. Extending the normal evaluator from 768 to 6144 changes the
latter to about 0.97% and 1.66%, not zero. The upper grazing term reduces
the cap upper-end error from about 0.95% to 0.25% in this check.

The replay's magnetic-energy history changes by less than 6e-7 in its
peak-normalized H norm. That is a useful sensitivity result, not a bound
on all current-energy directions. The volume/energy table still has SH
degree 384. These explicit boundary-only refinements must not be presented
as a complete volume/energy convergence test or used to remove the
production guard.

``boundary_faraday_fluxes`` also checks the integral law on fixed spherical
patches, independently of derivatives and the energy assembly:

.. math::

   \int_A\dot b_r\,r^2\sin\theta\,d\theta\,d\varphi
       +\oint_{\partial A}\mathbf E\cdot d\mathbf l=0.

Both terms are in volts with outward radial orientation. A manufactured
non-axisymmetric field checks all four edge signs, unequal radii,
longitude wrapping and deliberate violations. Patch quadrature must be
refined before shrinking a patch; improved integral residuals do not
replace pointwise convergence. For the degree-96 corrected replay, inner
patch errors at half-width 0.02 radians are about 0.005% on caps and
0.07%/0.10% on the closed endpoints.

Boundary Green tables can now be assembled without retaining all radial
source arrays. The two zero-normal endpoint kernels share radial samples;
streaming them changes neither the source nor the integral. For example::

   python -m scripts.tools.check_gap_reconstruction \
       --inner-radius 6500000 --outer-radius 9567149.797516344 \
       --dipole-moment=-7684585057622637 --current-degree 48 \
       --degree 1536 --max-order 1 --green-order 256 \
       --source-order 3072 --boundary-only --output boundary.npz

Pass this to ``check_mage_reconstruction --boundary-table boundary.npz
--boundary-singularities`` alongside the original volume ``--table``.
The audit records the separate resolutions and evaluation assumptions.
A boundary-only file is rejected as a volume/energy table.

The next trial, with regional degree 192 in every region but energy
summed only through SH degree 32768, fails Cholesky factorization of H.
It is not advanced with a shifted diagonal or a discarded eigenspace.
Equal polynomial counts in the closed band and caps do not mean equal
physical resolution: the cap coordinate is a square root of distance
from the footprint, and its high-degree combinations can concentrate on
far smaller angular scales. The audit now exposes ``--cap-degree`` for
regional traces so that closed-band refinement need not enlarge that
unresolved cap space. Common functions, gradients, continuation coefficients,
interface jumps and energy submatrices remain identical under this explicit
nested-space selection. This does not by itself certify the chosen metric.

Using closed degree 192 and cap degree 24 does complete the native-sector
replay with positive energy. With the analytic boundary terms included
in assembly and evolution, the ribbon residual relative to the **required
inductive change** is about 0.0185% on cap lines and 0.00023% on closed
lines. These are not percentages of the much larger background electric
field. Pointwise normal-Faraday checks still give roughly 0.63% and 1.10%
at closed endpoints when the normal evaluator is independently extended
to degree 6144. Integral patches with half-width 0.02 radians give about
0.0008% on inner caps, 0.20% on upper caps and 0.034%/0.055% on closed
endpoints. Patch averaging is an independent form of Faraday's law, not
a replacement for the pointwise check. The cap-degree-12 comparison is
underresolved and does not satisfy these checks.

.. _gap-surface-current-energy:

Independent surface-current evaluation of magnetic energy
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The preceding positive harmonic metric still misses energy in some
narrow trace combinations. A direct integral removes this expensive
**evaluation cutoff**, without removing any state or changing its norm.
Let :math:`\mathcal S` be the unit-sphere Newton single layer,

.. math::

   (\mathcal S f)(\mathbf n)
     =\int_{S^2}\frac{f(\mathbf n')}{4\pi|\mathbf n-\mathbf n'|}\,d\Omega',
   \qquad \mathcal S Y_{\ell m}=\frac{Y_{\ell m}}{2\ell+1}.

The angular-momentum components
:math:`\mathbf n\times\nabla_\Omega` preserve harmonic degree. Thus
the free-space magnetic energy of a potential jump :math:`[V]=a u` is

.. math::

   H_{\infty}[u,v]
     =\frac{a^3}{\mu_0}
       \left\langle\mathbf n\times\nabla_\Omega u,
         \mathcal S(\mathbf n\times\nabla_\Omega v)\right\rangle,
   \qquad U=\tfrac12H_{\infty}[u,u].

Its harmonic weights are exactly
:math:`\ell(\ell+1)/(2\ell+1)`, including the scalar-harmonic norms.
This includes the field regular below the sheet and decaying above it.
The finite-gap outer image and cross-boundary terms are **not** removed:
``potential_trace_operators`` supplies them unchanged. Only its
free-space inner-trace harmonic sum is replaced by this integral.

Longitude integration of the Newton kernel gives
:math:`Q_{m-1/2}(\chi)`, where

.. math::

   \chi=\frac{1-\mu\nu}{\sqrt{1-\mu^2}\sqrt{1-\nu^2}}>1.

These are `toroidal Legendre functions <https://dlmf.nist.gov/14.19>`_,
not additional toroidal magnetic states. Their
`logarithmic contact limit <https://dlmf.nist.gov/14.8>`_ allows a
symmetric product integral in each regional latitude coordinate.
In particular, the exact moments on :math:`[-1,1]^2` are

.. math::

   \iint P_n(x)P_m(y)\log|x-y|\,dx\,dy
     =\frac{8}{((n-m)^2-1)(n+m)(n+m+2)}

for positive even :math:`n+m`; they vanish for odd :math:`n+m`, and the
constant moment is :math:`4\log2-6`. Integration by parts using the
Legendre equation gives this expression. The diagonal logarithm is
integrated using these moments, and only a bounded remainder is sampled.
The exact remainder includes the coordinate Jacobian. No diagonal
displacement, artificial sheet thickness, averaging with a transpose,
eigenvalue clipping or physical regularization is used.

``regional_sheet_energy`` implements this independent energy integral.
Tests check the longitude kernel directly, known logarithmic moments,
the full SH eigenvalues and off-diagonal zeros, regional cross terms,
and convergence against a separately resolved harmonic sum. The special
functions and diagnostic product integration form an explicit CPU
boundary; physical gradient callbacks and returned regional arrays
retain the configured backend. Finite product integration must still
be refined and checked; its positivity is not asserted by construction.

For the fixed current-degree-48, closed-degree-192, cap-degree-24 native
space, the worst relative energy changes are:

.. list-table:: Trace-energy checks in the full constrained state space
   :header-rows: 1

   * - Evaluation comparison
     - Largest relative change
   * - Harmonic sum 16384 to 32768
     - 11.9%
   * - Harmonic sum 32768 to 65536
     - 2.09% relative to the 32768 metric
   * - Harmonic sum 65536 to the direct integral
     - 0.350%
   * - Direct-integral quadrature 512 to 1024
     - 0.0672%
   * - Direct-integral quadrature 1024 to 2048
     - 0.00477%

These are generalized energy comparisons over **all** resolved state
directions, not errors inferred from one favourable trajectory.
Reassembling and evolving with quadrature 2048 leaves the cap and closed
ribbon residuals above essentially unchanged. This is a converged-energy
sensitivity result for this space, not full current-field validation.

Use ``--trace-space regional --trace-energy-order 2048`` in
``check_mage_reconstruction`` to select the integral; ``--energy-degree``
is then unused. ``--trace-quadrature`` independently resolves the retained
harmonic continuation, and ``--cap-degree`` selects the physical cap
space. The audit records which energy evaluation was used. The ordinary
Simulation API and its production guard are unchanged.

The audit also differentiates the actual interior current field at fixed
off-interface probes. ``dipole_magnetic_residuals`` tests
:math:`\nabla\cdot\mathbf b=0` and
:math:`(\nabla\times\mathbf b)\times\mathbf B_0=0`, rather than
substituting the source into those identities. Manufactured torsional
and nonaxisymmetric potential fields check the spherical derivatives;
deliberate current and divergence defects must be detected. On the saved
native correction, current-field degree 192 gives a 0.0257% alignment
error and degree 384 gives 0.00934%, relative to the curl. Halving the
differentiation step leaves those errors stable. The divergence error is
below 1e-8 relative to the curl at the finer step. These are sampled
off-interface checks, not bounds on the singular current or a complete
volume-convergence proof.

The current-field energy has a separate check: retaining degrees 193--384
changes its largest generalized energy direction by 6.35e-6 (0.000635%)
relative to the degree-384 current metric. The two calculations use the
same toroidal field, source coordinates and positive volume quadrature.
Thus this measures a poloidal angular-energy increment, not radial/source
quadrature error or a bound on every omitted degree.

Refining the boundary and the evolving spaces separately
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Doubling the current-boundary degree from 1536 to 3072, with the analytic
terms retained, changes the correction history by 1.81e-8 in its
peak-normalized energy norm. At normal-evaluation degree 6144, the local
closed-endpoint Faraday errors decrease to about 0.28% and 0.51%.
Reducing the independent differentiation step from 1e-4 to 2.5e-5 radians
leaves these errors stable. They are spatial errors, not a favourable
finite-difference step or a solved algebraic residual.

Cap degree 24 to 48 changes that history by only 6.78e-9. Independently
doubling the outer-potential degree from 96 to 192 changes it by 1.38e-7,
and reduces the cap-ribbon error relative to the inductive change from
0.0187% to 0.00299%. The upper pointwise Faraday error decreases from
0.246% to 0.0564%. The closed-ribbon error is about 0.000085%; the
remaining local closed-endpoint error is larger and must not be hidden
by that integral result. At cap degree 48, changing energy-integral
quadrature from 1024 to 2048 changes the worst metric direction by
about 0.0105%. This is an independently resolved energy calculation,
not a claim that no further refinement is needed.

The same case can be evolved **without** the explicit fixed-load
interface constraint. Its correction history differs from the
constrained history by 3.16e-9 in energy norm. The final northern and
southern electric jumps are 1.49 and 1.22 nV/m. Its cap/closed ribbon
errors relative to the inductive change are 0.00292% and 0.0000863%.
This is evidence for recovering the natural interface condition from
the weak equations. It does not make a finite jump identically zero,
or validate arbitrary conductance changes. In particular, the fixed
embedding is a benchmark device, not the proposed general API.

The audit now permits separate ``--pedersen-scale`` and ``--hall-scale``
load changes; both default to 1.25. It assembles the changed physical
resistance tensor and evaluates
:math:`\Delta\mathbf E_I=R_1\mathbf K_1-R_0\mathbf K_0` directly.
No state is projected onto a new constraint space. The optional fixed
matching constraint explicitly rejects a changed Hall/Pedersen ratio.
Saved metadata records both conductance pairs in siemens. These are
spatially uniform numerical step experiments; they do not by themselves
validate a spatially varying load or the slow physical timescale limit.

Changing :math:`(\Sigma_P,\Sigma_H)` from (5, 3) S to (6.25, 2.25) S,
with the same unconstrained degree-192/48/192 space and evaluators,
gives the following independent checks:

.. list-table:: Opposite Hall and Pedersen load changes
   :header-rows: 1

   * - Check
     - Measured error
   * - Cap ribbon, relative to the inductive change
     - 0.000161%
   * - Closed ribbon, relative to the inductive change
     - 0.0000696%
   * - Local closed-endpoint normal Faraday, degree-768 evaluator
     - 0.0159% and 0.0138%
   * - Footprint electric jumps, north and south
     - 0.198 and 0.173 nV/m
   * - Sampled interior current misalignment
     - 0.00946% relative to the curl

The smaller relative errors than in the common-scaling test must not be
read as a uniform accuracy bound: the two forcing changes have different
inductive signal sizes. The sampled reference and response perturbations
are at most 0.349% and 0.358% of the background field at the fixed interior
probes. This supports the linearization there, not a pointwise bound on
the separating sheets or all possible inputs.

The same audit can now use an explicitly prescribed spatial load,

.. math::

   (\Sigma_P,\Sigma_H)(\theta,\phi)
      =(\Sigma_{P1},\Sigma_{H1})
       [1+c_\theta\cos\theta+c_\phi\sin\theta\cos\phi],
   \qquad \sqrt{c_\theta^2+c_\phi^2}<1.

``--conductance-contrast`` specifies these two coefficients. The bound
keeps Pedersen conductance strictly positive everywhere; no clipping is
used. The physical resistance is evaluated at the actual boundary points,
including diagnostic offsets, rather than projected onto the magnetic
space. A longitude-dependent load requires explicit independent periodic
quadrature, ``--longitude-points``. It mixes Fourier modes, and its inverse
is not Fourier limited. Consequently the optional finite-Fourier residual
attribution is omitted for that case; the ordinary ribbon and local
Faraday checks still use the actual unprojected electric field.

The magnetic response may have higher longitude order than the stored
drive. The input remains unchanged, not refitted or extrapolated.
Workflow tests exercise both a restricted input sector and a response
space larger than the input, with a two-dimensional positive load.
Those workflow tests check timing, energy passivity and agreement of
exponential and independent adaptive evolution, not spatial convergence.
They also refine the longitude quadrature from 24 to 48 points: the
energy-scaled operator changes by less than 2e-11 relatively in the
synthetic cases, including a response mode absent from the driving input.

For the native m<=1 run above, adding :math:`c_\theta=0.4`,
:math:`c_\phi=0` gives cap/closed ribbon errors of 0.000281% and
0.0000817% relative to the inductive changes. The local closed-endpoint
Faraday errors are 0.0496% and 0.0454% at the degree-768 normal evaluator;
the cap errors are 0.0173% and 0.00417%. Both footprint electric jumps
are about 1.48 nV/m. Interior current misalignment is 0.0170% relative
to its curl and remains stable when halving the differentiation step.
This is a resolved nonuniform-latitude load example with natural weak
matching, not validation of arbitrary two-dimensional conductance or
time-dependent physical forcing.

.. _gap-ribbon-angular-resolution:

Angular resolution of a ribbon integral
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The low-order native ribbon numbers above must be checked independently
of radial tabulation. An additional audit found a specific weakness:
near a closed-line apex, small radial cells can still span appreciable
colatitude. Gaussian quadrature per radial interval does not by itself
resolve a high-degree angular field.

An independent manufactured solution makes this measurable. For an
axisymmetric harmonic :math:`Y_{\ell0}` and smooth radial flux S(r), set

.. math::

   \dot b_r=\frac{\ell(\ell+1)S}{r^2}Y_{\ell0},\qquad
   \dot b_\theta=\frac{S'}r\partial_\theta Y_{\ell0},\qquad
   E_\phi=\frac Sr\partial_\theta Y_{\ell0}.

The other components vanish. This field is solenoidal and satisfies all
of Faraday's law, with ideal E for the dipole. It tests mapping, not
force-free magnetic reconstruction; its current need not align with B0.
Choose S proportional to
:math:`(r-a)^2(R-r)^2`, so the starting sheet E vanishes. At degree 384,
a closed path through the apex with 128 radial table panels has relative
electric reconstruction errors greater than one at quadrature orders
4 and 8. Order 24 agrees with the exact solution to about 2e-13.

The ribbon API now accepts explicit ``theta_breaks`` in degrees alongside
the existing radial breaks. Splitting the full colatitude range into
384 intervals and using six Gaussian nodes per resulting interval gives
about 8e-11 error in this example; 768 intervals gives about 1e-13.
This resolves angular structure rather than changing the current space,
boundary law or magnetic field. Both backends test the identity and the
reversed path. ``check_mage_reconstruction --ribbon-theta-intervals N``
selects these additional knots and records them in its diagnostic.

For a direct native interior test, E was reconstructed from the starting
sheet law and the full changing potential/current field, then differentiated
independently in r, theta and phi. On the checked closed-line probe in the
latitude-varying example, raising the per-radial-interval order from 4 to
16 reduces disagreement with the predicted transported boundary residual
from order 1e-4 to 2.7e-9 relative to the local magnetic rate. The actual
Faraday residual there is 0.0321%, inherited from the finite boundary
representation; the low-order integral had underestimated it.
This test distinguishes quadrature error from model error. It does not
make the remaining boundary residual zero, nor certify all native lines.

Repeating the full native m<=1 latitude-varying audit with 384 angular
intervals and six Gaussian nodes per interval gives ribbon errors of
0.000281% on cap lines and 0.0000873% on closed lines, relative to the
required inductive change. The absolute electric errors are 4.33e-11
and 9.23e-11 V/m, respectively. The magnetic energy, evolution matrices,
forcing, histories and rates are bit-for-bit identical to the run with
the earlier ribbon quadrature: these knots refine the independent check,
not the evolution. The local Faraday errors quoted above are unchanged
and remain larger than the integral errors. They must still be assessed
separately.

``check_mage_reconstruction --interior-faraday`` now reproduces this
kind of local check at four fixed interior probes. It reconstructs E
from the full changing field and actual sheet law, differentiates it
in all three coordinates, and records both the actual Faraday residual
and the residual predicted from the starting boundary. It is an optional
expensive diagnostic, not a correction to the evolution. The regression
uses independently differentiated ideal fields and a deliberately wrong
sheet E; the latter must propagate a nonzero boundary error without
masquerading as a mapping failure. Both magnetic polarities and array
backends are checked.

These diagnostic samplers evaluate only nodes with nonzero ribbon area
weights, grouping repeated radii within bounded field-evaluation batches.
The original sample order is restored before integration. Only exact
zero-weight padding is skipped: no tolerance removes a field sample,
mode or contribution. Regression tests compare both ribbon covectors
against the full unfiltered evaluation, including entirely null paths.

The four-probe native m<=1 interior test uses r=(7.2,7.8,8.6,7.6) Mm,
theta=(25,75,100,155) degrees and phi=(17,73,153,291) degrees. With
384 angular intervals, six Gaussian nodes and a 1e-4 derivative step,
the actual Faraday residual is 0.0150% relative to the magnetic-rate
norm. Disagreement with the transported seed residual is 2.60e-9;
the perpendicular part is 2.26e-9. The largest individual relative
Faraday error is 0.0321% on the southern branch of a closed line.
Thus the earlier single-probe result extends to both cap hemispheres
and both sides of a closed-line apex, without cancelling the nonzero
boundary error in the report.

.. _gap-native-three-orders:

Nested-space check with the retained m<=3 input
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A separate history study retains every longitude mode in the fixed
degree-20, m<=3 MAGE boundary fit. Its parent magnetic space has current
degree 24, closed-potential degree 96, cap-potential degree 24 and outer
degree 96. It uses the opposite Hall/Pedersen changes and latitude
contrast 0.4 above, with no explicit footprint constraint. This is the
full retained input, not all modes of the original native data.

To separate physical-space resolution from quadrature, inject each
nested space exactly with G and solve its own weak evolution:

.. math::

   H_c=G^T H G,\qquad W_c=G^T H A G,\qquad
   F_c=G^T H f,\qquad H_c\dot x_c=W_cx_c+F_c.

Normalized polynomial profiles, current balance and real Fourier phases
are unchanged. Each reference starts from its own equilibrium under the
same first boundary drive; the response starts from that same reference.
This re-solves the smaller problem rather than truncating a finished
trajectory. No eigenmode selection, fit, damping or state projection is
introduced. Reconstructing the original problem through these saved
operators reproduces its correction history to 6.2e-11 in the norm below.

.. list-table:: One space reduced at a time, all other degrees fixed
   :header-rows: 1

   * - Reduced degree
     - Largest relative correction-history error
   * - Closed potential 48 instead of 96
     - 1.28e-7
   * - Outer potential 48 instead of 96
     - 1.30e-6
   * - Cap potential 12 instead of 24
     - 8.97e-3
   * - Cap potential 18 instead of 24
     - 5.33e-8
   * - Cap potential 22 instead of 24
     - 4.36e-9
   * - Current 12 instead of 24
     - 4.22e-2
   * - Current 18 instead of 24
     - 1.44e-6
   * - Current 22 instead of 24
     - 2.09e-8

These are dimensionless energy-norm errors, not percentages. The norm
is the parent magnetic H, with errors normalized by the peak correction
norm over the five saved times. Both solutions use the original three
input timestamps. Coarsening all four degrees to (48,12,48,12) gives
3.94%; (24,6,24,6) gives 34.6%, in the order closed/cap/outer/current.
Thus the coarse spaces do not resolve this input, but nearby degrees
show rapid history convergence once they do. This does not establish
accuracy for every state direction, arbitrary higher-order inputs,
or pointwise derivatives at a current sheet.

This test holds the Green fields, boundary evaluation and quadratures
fixed. Their errors and the independently differentiated Faraday/current
residuals remain separate checks. ``--assembly-only`` saves an explicitly
named ``-assembly.npz`` checkpoint for such operator/history studies; it
does not write a completed field-audit report or replace an existing one.
Replay metadata now separates ``input_assumptions`` from the current
``model_assumptions`` and the explicit ``sheet_conductance_S`` values.
It no longer copies the input-producing experiment's load-change or
interior-solution description as though it described the replay.

Independently increasing cap degree from 24 to 48, and surface-current
energy quadrature from 1024 to 2048, changes the correction history by
5.62e-9 in the finer physical energy norm. The input and current energy
are bit-for-bit unchanged. On the common cap-degree-24 subspace, the
energy-metric difference has extreme relative generalized eigenvalues
-3.55e-5 and 1.72e-5. This checks the quadrature in every common metric
direction, not only along the driven history. It is not a bound for all
newly added cap-degree-48 directions.

The completed parent-space field audit gives the following checks, using
current-field degree 384, boundary degree 1536 with analytic tails,
normal continuation degree 768, and the refined angular ribbon rule:

.. list-table:: Independent m<=3 local and integral checks
   :header-rows: 1

   * - Quantity
     - Measured error
   * - Cap ribbon, relative to the inductive change
     - 0.00251%
   * - Closed ribbon, relative to the inductive change
     - 0.000171%
   * - Local cap-endpoint normal Faraday, inner / upper
     - 0.0377% / 0.0797%
   * - Local closed-endpoint normal Faraday, north / south
     - 0.0484% / 0.0616%
   * - Off-interface current misalignment, 126 probes
     - 0.0136% relative to the curl
   * - Footprint E_phi jump, north / south longitude RMS
     - 12.4 / 14.4 nV/m

The absolute cap/closed ribbon electric errors are 3.73e-10 and
1.98e-10 V/m. The current-alignment error is stable when halving the
independent derivative step; measured divergence is below 1e-8
relative to the curl. The largest unforced physical-energy growth rate
is -0.0223 per second, so every direction of this finite evolution is
contractive, not merely its eigenmodes. Bounded point batching also
leaves H, both evolution operators, forcing and histories bit-for-bit
unchanged; it reduces evaluation temporaries without altering the model.
These are sampled off-interface checks, not pointwise error bounds at
singular sheets or acceptance of arbitrary untested inputs.

Mixed boundary/interior batches now select their physical evaluators
before doing numerical work. Previously the audit computed volume values
at boundary points and then replaced them with the refined boundary
traces. The values were correct, but that volume calculation was wasted.
A regression checks that mixed and separate sampling produce the same
magnetic map; this cleanup changes neither boundary laws nor states.
The inner-trace correction also retains the harmonic gradient and
continuation as composed maps instead of forming their full product.
On two saved native states at 128 points with 2050 trace coordinates,
this contraction took 0.014 s instead of 0.218 s in one local CPU check,
with a difference of 1.8e-14 relative to the physical gradient. This is
an isolated application benchmark, not a whole-simulation speedup.
Outer-only requests need no inner-trace correction at all.

Holding the physical current coefficients fixed and evaluating their
field at degree 192 instead of 384 gives 0.0273% current misalignment
on the same 126 probes, versus 0.0136% at 384. Both values are stable
under derivative-step halving. This is a refinement of the current-field
representation, not a refit of the current or a re-solved trajectory.
It measures the angular reconstruction error separately from the
history and ribbon checks.

The volume Green integral now accumulates the same source nodes and
ordinary/logarithmic weights in batches of at most eight radii. This
bounds the quadrature-by-harmonic-by-current temporary without changing
the source, interpolation nodes, state space or radial Green images.
Independent manufactured polynomial and grazing-logarithm sources test
the result with both backends. A degree-2048 dipole-source regression
also checks that an inactive branch never evaluates a growing power:
its argument is one before the zero branch weight is applied. This is
arithmetic on unused terms, not a displacement of a physical singularity.

The full m<=3 interior-E audit is now complete at the same four physical
probes used for m<=1 above. Reconstructing E from the sheet and then
independently differentiating it gives a Faraday residual of **0.0189%**
relative to the local magnetic-rate norm. The absolute residual norm
is 4.95e-15 T/s, against 2.62e-11 T/s for the rate. Its discrepancy from
the transported sheet residual is 2.75e-9 relatively, the perpendicular
part is 2.09e-9, and ``norm(r*div(B_dot))/norm(B_dot)`` is 9.12e-11.
Individual Faraday errors at the north-cap, north-closed, south-closed
and south-cap probes are 0.00764%, 0.00434%, 0.0314% and 0.0335%.
Thus the reconstructed interior E obeys the independent propagation
identity to much better accuracy than the finite sheet law satisfies
normal Faraday. This supports the mapping at these probes; it does not
turn the nonzero boundary residual into a passed zero-error check.

The footprint trace has a separate refinement. At cap degree 48,
raising the closed-region degree from 96 to 192 reduces the northern
and southern electric jumps from 13.3/15.4 to 5.64/6.52 nV/m. The
finer correction history differs from the original 96/24 case by
6.52e-9 in energy norm. Small bulk changes therefore do not by
themselves establish local trace accuracy. The measured jumps decrease
without imposing a fixed-load algebraic constraint, projecting the
state after a conductance change, or adding a layer width.

The inner normal Faraday residual has a separate evaluation check.
Hold the magnetic trajectory and the actual sheet law fixed, and raise
only the harmonic continuation of the regional potential. On the same
twelve sheet endpoints, the residual norm relative to the normal magnetic
rate is 0.0436%, 0.0314%, 0.0225% and 0.0240% at continuation degrees
768, 1536, 3072 and 6144. The corresponding absolute RMS errors are
6.04e-15, 4.34e-15, 3.11e-15 and 3.33e-15 T/s. Halving the finite-difference
step changes these figures negligibly. Raising the actual closed/cap
degrees to 192/48, but retaining the degree-768 evaluator, still gives
0.0436%. With the degree-1536 evaluator, that finer state gives 0.0307%
instead of 0.0314%, with an absolute RMS error of 4.25e-15 T/s; halving
the derivative step again leaves the result stable. Thus the smaller
footprint jump does not remove the off-interface Faraday residual.
Evaluator error explains part of it, but these numbers
do not show convergence to zero by increasing that cutoff alone. Further
current/Green and state-space refinement must be kept distinct; no part
of this residual is subtracted from the physical electric field.

The independent boundary Green refinement holds those native current
coordinates fixed while raising the magnetic degree 1536 to 3072,
the radial Green quadrature 256 to 512 and the angular source quadrature
3072 to 4096. For the final reference, response and correction rate,
the maximum retained-coefficient change over the two spheres is
1.30e-9, 1.32e-9 and 4.34e-10, respectively, in the spherical magnetic
L2 norm. Including the added harmonics changes the poloidal field by
2.94e-6, 2.97e-6 and 7.96e-7 relative to that same field part. This
comparison concerns the integrable volume-current poloidal field only;
it excludes the separate sheets and unchanged analytic toroidal field.
It separates Green-quadrature error from harmonic truncation, but does
not substitute for re-solving the history or testing derivatives.

The volume table has an analogous fixed-current comparison. Raising
field degree 384 to 512 and source quadrature 400 to 600, with the same
128 radial panels and 128-point Green quadrature, changes the retained
coefficients by at most 2.45e-13 relative to the sampled poloidal norm.
Including the new harmonics changes the reference, response and correction
rate by at most 6.07e-5, 6.15e-5 and 6.90e-5 on the sampled spheres.
These are poloidal field-evaluation differences, not errors of the
re-solved history or a radial-interpolation convergence test.

Checking only the correction can conceal shared errors. In the 192/48
potential space at normal-evaluation degree 1536, the total reference
and total response have sheet Faraday RMS errors 1.34e-14 and
1.44e-14 T/s on those twelve probes. Relative to their own magnetic
rates these are 1.10% and 0.100%; the reference rate is much smaller.
Their difference has the smaller 4.25e-15 T/s error reported above.
Halving the derivative step leaves all three stable. Consequently the
audit now reports both total fields and their correction at both
boundaries, including absolute errors and rate norms. A manufactured
two-field regression deliberately gives both totals the same Faraday
defect: their difference satisfies the equation, but neither total
passes its own check. This changes the audit, not the evolved fields.

The nearby nested-space re-solves also retain both total histories. With
the same magnetic evaluator, reducing current degree 24 to 18 changes
each total by at most 1.32e-7 in its own peak-normalized magnetic-energy
norm. Degree 22 gives maxima 7.26e-9 and 7.68e-9 for reference and
response. Reducing cap degree 24 to 18 gives 3.49e-9 and 4.16e-9.
These checks support convergence of the total magnetic histories as well
as the correction; they do not bound derivatives or a shared error in
the fixed magnetic evaluator.

The inner normal field can also be checked without a harmonic cutoff on
its free-space part. For the same potential jump u,

.. math::

   q_{I,\mathrm{free}}=\mathcal S(-\Delta_\Omega u),\qquad
   q_{I,\ell m}=\frac{\ell(\ell+1)}{2\ell+1}u_{\ell m}
       +\frac{\ell^2}{2\ell+1}(a/R)^{2\ell+1}u_{\ell m}
       -\ell(a/R)^{\ell-1}v_{\ell m}.

The remaining image and cross-boundary terms converge exponentially.
For a regional trace :math:`u_m=(1-\mu^2)^{m/2}f(\mu)`, its ordinary
Laplacian source within each region is

.. math::

   -\Delta_\Omega u_m=(1-\mu^2)^{m/2}
       [-(1-\mu^2)f''+2(m+1)\mu f'+m(m+1)f].

The distributional source also contains the footprint lines
:math:`-\sin\theta_h[\partial_\theta u]_h\delta(\mu-\mu_h)`, with
jumps taken in increasing colatitude. Omitting these terms would change
the field. The same longitude-integrated Newton kernel used for the
energy above evaluates this source. Its contact logarithm is integrated
analytically, and the cap coordinate cancels the integrable 1/v source
singularity. Smooth harmonic eigenvalues and the distributional
integration-by-parts identity provide independent checks.

On the saved 192/48 trajectory, tightening the relative integral
tolerance from 1e-7 to 1e-9 changes the sampled total normal rates by less
than 5.2e-21 T/s. With the sheet law unchanged, the reference, response
and correction Faraday RMS errors are still 1.31e-14, 1.51e-14 and
3.17e-15 T/s, respectively (1.08%, 0.105% and 0.0229% relative to
their own rates). Thus normal harmonic truncation explains some of the
correction error, but not the larger error shared by the total fields.
This independent evaluation does not replace the evolved normal field,
subtract a residual from E, or establish full native convergence.

Holding that trajectory fixed but using the degree-3072 current-boundary
table instead of degree 1536 reduces the reference sheet residual to
0.143% with the harmonic normal evaluator. Combining the refined
boundary field with the direct normal integral gives reference, response
and correction RMS errors 1.92e-15, 2.29e-15 and 5.23e-16 T/s. This
isolates a substantial boundary-evaluation contribution; it is not a
new solution of the refined weak equations.

A joint reassembly uses current-field degree 512, boundary degree 3072,
normal degree 1536, closed/cap/outer degrees 192/48/192, and refined
source, boundary, magnetic-energy and trace quadratures. Its original
degree-20, m<=3 input coefficients and timestamps are bit-for-bit
unchanged. Against the 96/24/96 parent above, the maximum history changes
in the finer magnetic-energy norm are 5.89e-7 for the reference,
5.98e-7 for the response and 3.36e-7 for their correction. On the common
state space the metric difference has extreme relative eigenvalues
-3.55e-5 and 1.75e-5. In the unchanged current space alone they are
-1.46e-5 and 1.75e-5. These small metric changes include the independently
refined positive volume quadrature, not just added angular harmonics.

For this re-solved history, the direct-normal sheet checks give RMS
errors 3.16e-15, 3.49e-15 and 7.30e-16 T/s for reference, response and
correction: 0.260%, 0.0243% and 0.00527% of their respective rates.
The harmonic normal evaluator instead gives 0.199%, 0.0328% and
0.0272%. The two evaluations test the same state; their discrepancy
remains a numerical error, not an alternative physical definition.
Halving the derivative step leaves these results stable, and doubling
the direct current/sheet source quadrature from 600 to 1200 changes
them negligibly. The re-solved total fields therefore improve
substantially, but their derivatives do not follow from history
convergence alone. These checks neither require gap density nor modify
the declared inertia-free approximation.

The corresponding **total upper-boundary** check is less converged than
the correction alone. On six fixed off-interface probes, increasing the
outer trace from 96 to 192 within the joint refinement reduces the
reference's Faraday residual from 22.0% to 4.34% of its rate, and the
response's from 4.45% to 0.883%. The correction changes from 0.0797% to
0.0212%. The finer absolute RMS errors are 5.18e-14, 5.27e-14 and
1.16e-15 T/s respectively. Much of the total error is shared by both
solutions and therefore cancels from their difference. Halving the
finite-difference step leaves the upper results stable. Applying only
the finer boundary-current evaluator to the older trajectory instead
gives 22.1%, 4.47% and 0.0800%; it does not resolve this discrepancy.
Thus convergence of the evolving normal trace, not just evaluation of
its current field or convergence of the correction, remains essential.

An isolated 192-to-384 enrichment of the upper trace keeps every other
state space, magnetic table, load, input coefficient and time knot fixed.
The unchanged current/inner work and energy blocks are reused; each new
coupling is assembled from the original boundary-work integral. Existing
upper rows and drive rows agree with the stored assembly to 3.5e-15 and
4.7e-15 relatively. The new total upper residuals are 0.821%, 0.164%
and 0.00345% for reference, response and correction on those same probes.
Maximum magnetic-history changes from degree 192 are 6.92e-8, 7.00e-8
and 1.65e-8 respectively. The current energy and the restricted old
energy metric are bit-for-bit unchanged. The maximum unforced relative
energy growth rate remains negative, -0.0222800572/s.

The saved magnetic **rates** converge too, using the finer H rather than
the state amplitude as their scale. At the final time the relative norms
of the 192-to-384 rate differences are 2.26e-7 for the reference,
3.54e-8 for the response and 1.06e-8 for their correction. Across all
five saved output times, differences relative to each history's peak
rate norm are at most 1.59e-6, 1.46e-7 and 1.14e-8 respectively. The
largest total-rate change occurs at the native input jump; the almost
zero equilibrium rate is not used as a denominator. These results
exclude a growing magnetic-rate norm in this particular enrichment;
they do not establish an infinite-dimensional bound or uniform
pointwise convergence near grazing.

The jointly refined 192/48/192 history also passes the independent
correction ribbon check more tightly than its 96/24/96 parent. With
the original order-six, 768-angle-interval quadrature, residuals relative
to the **required inductive change**, not the full endpoint field, are
8.27e-6 on cap lines and 1.98e-7 on closed interhemispheric lines. Their
absolute electric RMS residuals are 1.23e-10 and 2.29e-11 V/m. The
parent's corresponding relative values were 2.51e-5 and 1.71e-6.
The check uses the full magnetic-rate reconstruction, including the
normal-potential, volume-current and sheet fields. The completed
recovery from the saved history omits the optional Helmholtz error
attribution; it does not alter either endpoint electric field or the
ribbon equation. These are correction checks on the 192-degree outer
history, not total-field checks or a ribbon test of the later isolated
384-degree upper enrichment.

The later outer-degree-384 audit now checks **both total solutions** as
well. On the same nine fixed off-interface lines, reference/response
ribbon residuals relative to their respective required inductive changes
are 7.10e-5/3.26e-5 on caps and 3.62e-6/1.56e-7 on closed lines. Absolute
electric RMS errors are 5.28e-10/5.89e-10 V/m on caps and
5.88e-12/1.83e-11 V/m on closed lines. The correction gives
7.89e-6 and 1.98e-7 respectively. This audit uses order-six quadrature,
384 angular intervals and all radial table breaks, with the original
600-point source quadrature. The full magnetic rates and physical
endpoint laws are retained; no electric-field remainder is subtracted.
These small total residuals are not an extrapolation from the correction
or a uniform bound at the separating sheets.

Independent volume differentiation checks the total response at radii
(7.2, 7.8, 8.6, 7.6) Mm, colatitudes (25, 75, 100, 155) degrees and
longitudes (17, 73, 153, 291) degrees. Its full Faraday residual is
1.62e-4 of the magnetic-rate norm, while disagreement with the
independently predicted sheet-inherited :math:`\lambda\mathbf B_0`
residual is 3.28e-8. The radially scaled divergence of the magnetic
rate is 8.83e-11 in the same normalization. This uses 128-point
source quadrature, 384 angular intervals and a 1e-4 derivative step;
the saved magnetic history and Green table are unchanged.

The total reference, checked at the same resolution and probes, has an
aggregate Faraday residual of 2.27e-3 of its rate. The individual relative
errors are 0.0124%, 2.56%, 0.167% and 0.0719%; the aggregate is not a
bound on these local ratios. The discrepancy beyond the transported
sheet residual is 3.56e-7 in the aggregate normalization, and the scaled
magnetic-rate divergence is 2.37e-9. Thus the reference has a larger
finite-resolution sheet defect than the response, despite accurate
ribbon transport. It must not be certified from the correction alone.
Repeating all four reference probes with 600-point source quadrature
leaves the aggregate error at 0.2274% and the largest local error at
2.56%. The magnetic-rate change is 1.20e-12 relatively, and the curl-E
change is 3.59e-7 of the rate. The independently propagated sheet
residual changes by almost the same amount. The remaining discrepancy
is not resolved by merely increasing this source quadrature.

At the 8.6-Mm closed-line probe, simultaneously doubling source quadrature
and angular subdivision and halving the derivative step changes the
Faraday residual from 1.52292e-4 to 1.52235e-4 of the rate. The curl-E
change is only 5.76e-8 of that rate, and the residual beyond the predicted
sheet contribution falls from 1.39e-8 to 1.70e-9. The magnetic rate itself
changes by 1.03e-13 relatively. This distinguishes the persistent
finite-resolution sheet error from the much smaller mapping/evaluation
error. The combined refinement does not separately assign an error to
each quadrature, nor establish uniform convergence near a singular sheet.

An independent whole-sphere integration of upper Faraday tests separates
resolved and unresolved harmonics, without changing either field. With
1200 Gaussian points per hemisphere and the 192-degree state, the total
reference and response residuals within the retained band have angular
L2 RMS values 1.28e-18 and 1.30e-18 T/s: 1.46e-6 and 1.85e-7 relative
to their full rate norms. The much larger residual occupies the omitted
harmonics. On tests through degree 384 its angular H-minus-one RMS is
1.17e-15 and 1.18e-15 T/s. This is a finite-test lower bound, not a
bound on the full tail or a claim of uniform pointwise convergence at
the grazing interface. It supports consistent Galerkin truncation as
the cause of the observed upper error; it does not justify discarding
that error when deciding which resolution is adequate.

With the same independent 1600-point-per-hemisphere quadrature and
tests through degree 768 for **both** states, the 192-to-384 enrichment
reduces the whole-sphere H-minus-one residual from 1.19e-15 to
2.03e-16 T/s for the reference, and from 1.20e-15 to 2.06e-16 T/s for
the response. The finer retained-band L2 residual is 5.45e-6 and 7.01e-7
of the respective rate norms. The unresolved band still has appreciable
L2 residual, 10.9% and 1.38% respectively, concentrated near the grazing
region. The much smaller pointwise errors at the six off-interface
probes must therefore not be quoted as uniform or whole-sphere accuracy.
Halving the pointwise derivative step leaves the degree-384 results
unchanged to the quoted digits.

The optional high-order boundary Helmholtz attribution also exposed a
floating-point classification issue, not a physical singularity at its
sample points. Square-distance quadrature approaches the upper equator
closely enough that ``sin(theta)**2`` can round to one at an off-sheet
point. The terminating-sheet evaluator now compares the supplied angle
with the sheet angle, and its regular-current mask uses the cosine.
No quadrature node is moved and no tolerance or sheet width is added.
Exact on-sheet evaluation still requires one-sided limits. Both array
backends exercise these limits and the original clustered quadrature.
The saved native evolution is unaffected; this corrects its diagnostic
evaluation at much more tightly clustered points.

The total reference and response are also checked against the complete
off-sheet Ampere source, not only against the direction of B0. The
terminating half-sheet primitive has a polar factor and therefore carries
regular cap current as well as its distributional sheet. For
:math:`F=a\beta(f/f_c)^p\operatorname{sgn}\mu` on caps, with
:math:`p=1+|m|/2`, its regular source is
:math:`\mu_0\mathbf j=(a/M)(\partial F/\partial f)\mathbf B_0`.
``grazing_volume_current_operator`` evaluates this part explicitly. An
independent finite-difference curl of the magnetic primitive checks its
signs, radius factors and both Fourier phases with NumPy and JAX.
The native audit adds this source to the integrable current-basis source;
only the delta sheets themselves vanish at the off-interface probes.

On the 126 fixed probes, the reference's full Ampere residual decreases
from 0.0206% at field degree 384 to 0.0110% at 512, with the state held
fixed. The total response gives 0.0111% at 512. The radial component is
accurate to below 7e-12 relative to its own nonzero source; the remaining
defect is the independently resolved transverse current. Halving the
derivative step leaves the full residual stable. Coarsening the radial
table from 128 to 64 panels, retaining exactly every second stored node
and both boundary radii, changes the differentiated reference current by
1.33e-5 relatively and raises its full residual to 0.0114%. This separates
radial interpolation sensitivity from angular truncation. It is not a
128-to-256-panel comparison or a uniform error bound at singular sheets.

There is also an independent exact-solution check of this weak assembly.
For a rigidly rotating dipole, :math:`\mathbf E=-\mathbf v\times\mathbf B_0`
is ideal and its magnetic rate is a known degree-one potential field.
Its boundary work equals the magnetic-energy rate against every tested
regional potential, while the work against all continuous-current,
paired-sheet and independent half-sheet directions vanishes. This checks
that no spurious FAC rate is required for the known three-dimensional
solution. The regression runs with both array backends and does not use
an evolved numerical trajectory as its expected answer. It tests the
newer continuum-energy construction; it does not remove the finite-cell
volume term from ``DipoleGap``.

A complementary axisymmetric test has a nonzero changing current:

.. math::

   \dot b_\varphi={\dot\beta\over2}(a/r)^3\sin^3\theta,\qquad
   E_\theta={a^3\dot\beta\over r^2}\sin\theta\cos^2\theta,\qquad
   E_r=-{a^3\dot\beta\over2r^2}\sin^2\theta\cos\theta.

Its current is proportional to the dipole flux and fits the stated
continuous polynomial coordinates exactly. The common magnetic Gram
recovers the independent norm
:math:`16\pi a^3[1-(a/R)^3]\dot\beta^2/(105\mu_0)` and its action equals
the work of this explicit E against every volume-current, paired-sheet
and half-sheet test. Both backends pass. Together these two exact
solutions test potential and current rates; they do not replace the
native spatial-convergence checks.

.. _gap-equatorial-trace-enrichment:

Independent upper-equatorial trace enrichment
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The terminating sheets meet the upper sphere at grazing incidence. The
native upper-potential coefficients have algebraic rather than exponential
tails. Comparing disjoint harmonic bands suggests cubic and logarithmic
equatorial terms, not an additional exterior condition. This motivates a
small admissible enrichment; it is not a proof of a complete asymptotic
expansion for arbitrary loads.

``check_regional_traces.equatorial_potential_traces`` adds, for each real
Fourier phase :math:`h_m`, the two potential functions

.. math::

   (\sin\theta)^{|m|}h_m(\varphi)|\mu|^3,\qquad
   (\sin\theta)^{|m|}h_m(\varphi)\mu^3\log|\mu|,
   \qquad \mu=\cos\theta.

Both are C2 and have finite magnetic energy. Their retained low harmonics
are subtracted, and their amplitudes are independent coordinates of the
same magnetic potential v=V(R)/R. No fitted asymptotic amplitude, sheet
width, damping, cutoff on the solution, or new exterior state is supplied.
The exact angular gradients enter the boundary law, including
:math:`\mathbf b_t=-\nabla_\Omega v` for the pure upper-potential part.
Harmonic continuation still evaluates the normal and interior fields and
must be refined independently. The energy includes the continuation tail,
with weights :math:`R^3\ell\|Y_{\ell m}\|^2/\mu_0`.

The same native m<=3 history was re-solved with only fourteen additional
coordinates: 5284 instead of 5270. The degree-384 harmonic block, current
energy, input coefficients and original three timestamps are unchanged.
Both reference and response are re-integrated; this is not a modification
of a finished trajectory. The largest history change is below 8.7e-9 in
each total solution's peak-normalized magnetic-energy norm. The maximum
unforced relative energy growth remains -0.0222801 per second.

.. list-table:: Upper Faraday checks before and after enrichment
   :header-rows: 1

   * - Check
     - Harmonic reference / response
     - Enriched reference / response
   * - Six off-interface probes, relative to their own rate norms
     - 0.821% / 0.164%
     - 0.0212% / 0.00425%
   * - Degrees 385--768, angular L2 relative to the full tested rate
     - 10.9% / 1.38%
     - 0.0367% / 0.00458%
   * - Degrees 385--768, angular H-minus-one RMS (T/s)
     - 2.03e-16 / 2.06e-16
     - 5.99e-19 / 5.98e-19

The harmonic-band test uses independent 1600-node-per-hemisphere Gaussian
quadrature and seven offset longitudes. The retained degrees through 384
have residuals 5.45e-6 and 7.01e-7 relative to the tested rate norms.
The label "degrees 385--768" is literal: after enrichment this is not
the orthogonal complement of the entire state space. Neither finite-band
test bounds the untested tail or the pointwise error at the equator.
Halving the independent finite-difference step preserves the quoted
off-interface results to about three significant digits.

Extending the independent tests through degree 1536, with 2400 Gaussian
nodes per hemisphere, gives above-degree-384 L2 residuals of 11.6% and
1.46% for the harmonic parent, versus 0.0584% and 0.00735% for the enriched
reference and response. Raising the enriched audit quadrature to 3200
changes those last values to 0.0540% and 0.00673%; the total angular
H-minus-one residuals are about 6.93e-19 T/s. Thus quadrature uncertainty
is still visible in the much smaller residual, and the added test band
also matters. The robust conclusion is the large reduction, not a
precision claim based on the last quoted digit or a bound beyond 1536.

Increasing the new tails' energy sum from degree 4096 to 8192 changes
their diagonal norms by at most 6.83e-7 relatively; 8192 to 16384 changes
them by 1.07e-8. The re-solve uses 8192. This tests the added tails' energy,
not every direction of the pre-existing magnetic metric. Independent
regressions check their gradient moments, energy under continuation
refinement, both Fourier phases, polar limits, and both array backends.

The repository replay enables this with ``--outer-trace-space equatorial``;
``--energy-degree`` resolves the new tail energy. It stores the upper
continuation ``Pv`` explicitly. ``--upper-faraday-tests 768 1600`` runs the
independent whole-sphere check of both total fields, retaining signed
coefficients and angular dual norms. Test degree and quadrature are
independent of the evolved space and are not acceptance tolerances.
The native comparison retains the previous study's continuation 1536,
closed/cap degrees 192/48, current degree 24, field/boundary degrees
512/3072, and boundary quadrature 800. The analytic boundary singularity
evaluation and regional surface-current energy integral remain enabled.

The ionospheric twelve-probe residual is unchanged: 0.199% for the total
reference, 0.0329% for the total response, and 0.0272% for their correction,
using the harmonic normal evaluator. Thus this is a successful upper-trace
refinement, not validation of the entire coupled solution. It does not
justify removing the curved ``Simulation`` guard or calling the ordinary
saved-result and restart integration complete.

An independent interior reconstruction of the enriched reference confirms
the distinction. At the same four probes, with source quadrature 128,
384 angular ribbon intervals and derivative step 1e-4, the full Faraday
residual remains 0.2274% in the sampled magnetic-rate norm. The largest
local relative value is 2.56%. Disagreement with the transported seed
residual is 3.61e-7 relative to that norm; the perpendicular residual is
2.28e-7. Thus the upper improvement does not conceal the separate
ionospheric error or turn a small transport defect into a claim that
the complete Faraday residual vanishes.
Repeating the interior audit with source quadrature 600 gives 0.2274034%
instead of 0.2274030%, and the same 2.56% worst local relative value.
Its transport discrepancy remains 3.61e-7. Increasing this quadrature
therefore does not explain or cure the remaining seed error.

A fixed-state work check also separates lower-boundary quadrature from
trace resolution. Its pure inner-potential test rows have no upper
traction, so their exact weak equation is
:math:`(H\dot x)_u=-\int_I K_u\cdot E_I\,dS`. Independently recomputing
this work at boundary order 800 gives relative residuals 3.38e-6 and
1.50e-7 for the total reference and response. Order 1600 gives 3.40e-6
and 1.59e-7; the work changes by only 4.19e-7 and 4.88e-8. These ratios
use the dual norm from the inner-potential block of H, not a pointwise
Faraday norm. They support consistency of the retained assembly rows,
but cannot bound their unrepresented strong residual. Neither source
quadrature nor lower boundary-work quadrature removes the outstanding
field/trace representation limitation.

.. _gap-inner-trace-resolution:

Separating lower-boundary field and potential resolution
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A further fixed-history check keeps the enriched upper potential and all
solved states unchanged. The current-boundary field is evaluated through
degree 6144 instead of 3072. Its volume-current moments are contracted
with the four saved state/rate vectors before Green integration; this
avoids constructing every current-basis column. An independent low-degree
comparison with the ordinary projection agrees to 1.1e-14 relatively.
The source quadrature is 4096. At radial Green order 256, the retained
inner-boundary coefficients agree with the previous degree-3072 table
to at most 4.8e-14 in their spherical magnetic norm.

Use the independent Newton surface integral for the normal magnetic rate,
not just its degree-1536 harmonic continuation. On the same twelve probes,
the reference and response Faraday residuals then change as follows:

.. list-table:: Fixed-history lower-boundary evaluation
   :header-rows: 1

   * - Current-field degree
     - Reference, relative to its normal rate
     - Response, relative to its normal rate
     - Reference / response absolute RMS (T/s)
   * - 3072
     - 0.259%
     - 0.0243%
     - 3.15e-15 / 3.49e-15
   * - 6144
     - 0.117%
     - 0.00996%
     - 1.42e-15 / 1.43e-15

The correction's relative residual at 6144 is 0.00184%. Halving the
finite-difference step from 2.5e-5 to 1.25e-5 leaves the sampled derivative
check stable. Radial Green order 128 instead of 256 gives 0.116% and
0.00985%, so this smaller quadrature uncertainty must also remain visible.
With the truncated normal evaluator the reference instead appears to
plateau near 0.2%; mixing that evaluator's error with current-field error
would obscure this improvement. These are independently evaluated fields
on a fixed trajectory, not a reassembly and evolution at degree 6144.
The high-degree upper trace requires its own quadrature checks; this
inner-boundary result is not a replacement of both boundary tables.

The lower potential was also experimentally enriched by fourteen
independent footprint logarithms, two for every retained Fourier phase:
:math:`\sin^{|m|}\theta\,h_m(\varphi)(\mu-\mu_h)^2\log|\mu-\mu_h|`.
Their amplitudes are not supplied by the current or fitted to a residual.
The first re-solve at boundary order 800 made the local error worse:
3.08% and 0.240% for the reference and response with harmonic normal
evaluation. Its new test rows satisfy their own quadrature but fail when
that integration is independently refined. Thus this run is **not** an
accepted trace improvement. Localized new modes need a separate work
quadrature check, even when the old retained rows were already accurate.

Refining the added work rows and columns to order 3200, and their magnetic
energy integral to order 3072, reduces the local probe errors but does not
improve on the existing space. The unchanged old blocks are retained in
this controlled enrichment. The re-solved residuals are 0.266% / 0.0366%
with harmonic normal evaluation, and 0.335% / 0.0301% with the independent
normal integral. The latter compare with 0.259% / 0.0243% for the original
space at the same current-field resolution.

These added rows are still not independently quadrature-converged. Their
relative residuals in the dual norm of their magnetic-energy block are
8.05e-6 / 4.15e-7 at the assembly's work order 3200, but 1.20 / 0.126
when re-evaluated at order 6400 on the same histories. These ratios refer
only to the fourteen new weak rows and their own right-hand sides, not
the full model or a pointwise Faraday norm. The extra coordinates are
therefore **not adopted** in the repository replay. This does not rule
out logarithms in a differently resolved discretization; neither their
benefit nor their convergence has been established here.

The refinement exploits only this load's exact axial symmetry: each
absolute Fourier order retains both real phases and all its magnetic
coordinates. No eigenmode is discarded. Before using this accelerated
experiment, its sector solves were compared with the full coupled parent
histories. Maximum peak-normalized magnetic-energy-norm differences were
below 5.9e-11 for both histories and 6.8e-9 for both rates. Reconstructing
work as H times a saved physical-coordinate evolution matrix amplifies
floating-point errors; analytically forbidden off-sector entries were
about 1e-11 in relative matrix norm. This sector-specific experiment is
not an automatic solver choice or a symmetry assumption in the ordinary
workflow.

Boundary preparation now avoids repeated sheet Green integration for
every spatial batch. ``prepare_current_boundary_field`` prepares both
spheres once, retains analytic toroidal fields and optional singular
tails, and returns ordinary composed LinearMaps. A few state vectors are
contracted before harmonic synthesis; materialization remains available
for assembly. On 128 native points and four saved fields, repeated
evaluation takes about 0.237 s rather than 1.06--1.28 s in one local CPU
measurement, with a relative field difference of 6.4e-15. This is a
boundary-evaluation benchmark, not a whole-simulation speedup. NumPy/JAX
regressions check both boundaries, axisymmetric and nonaxisymmetric
sectors, analytic tails, adjoints, batches and materialized application.
No new cache object, physical state or numerical damping is introduced.

.. _gap-independent-inner-work:

Independent normal evaluation and retained boundary work
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The direct Newton normal evaluator is now a reusable audit function,
``check_regional_traces.regional_newton_trace``. It integrates the bulk
and both footprint-line sources without a harmonic cutoff on the free
part. Its adaptive quadrature estimates are reported, not treated as
rigorous bounds on the solution. Analytic harmonic eigenmodes, finite-gap
image signs, scalar/batched input and nonsmooth regional traces are
regression-tested. The CPU integration accepts coefficients from either
array backend without changing that backend.

For regional replay, ``--inner-normal-tolerance 1e-8`` selects this
independent normal-rate diagnostic. The report retains the harmonic
normal rate for comparison; the new evaluator does not change the
trajectory, the sheet electric field, or the ribbon reconstruction.
On the saved native 192/48 enriched-upper trajectory, reducing the
integration tolerance to 1e-10 changes the twelve normal-rate samples
by at most 6.2e-23 T/s. This is far below their remaining Faraday errors.

The retained inner-potential work rows are also tested independently on
the two final total states. Keep the saved H and rates fixed, and compare
H times the rate with the integrated physical sheet work. Normalize by
the former, in the dual norm of the inner-potential energy block:

.. list-table:: Fixed-history inner work residual
   :header-rows: 1

   * - Current-field degree
     - Boundary quadrature order
     - Reference
     - Response
   * - 3072
     - 1600
     - 0.000340%
     - 0.0000159%
   * - 6144
     - 1600
     - 0.0398442%
     - 0.00442579%
   * - 6144
     - 3200
     - 0.0398441%
     - 0.00442578%

The higher-field result is stable under quadrature refinement but differs
from the original assembled equations. Thus improving field evaluation
alone does **not** make the saved trajectory a solution of the finer
equations. Reassembly and re-evolution remain necessary. Independent SH
tests through degree 1536 also retain nonzero finer-scale Faraday
residuals; neither these finite tests nor the retained-row norm bound
the untested tail or prove general closure.

The exact footprint E_phi jump report now retains reference, response
and correction separately, like the off-interface Faraday checks. For
the same native history their northern RMS jumps are 13.72, 11.11 and
2.62 nV/m; their southern jumps are 12.63, 15.74 and 3.14 nV/m. Reporting
only the correction concealed much of this shared transmission error.
No continuity constraint, smoothing, fitted correction or new physical
term is introduced by these checks.

.. _gap-refined-inner-work-replay:

Re-solving with the finer lower-boundary field
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The next experiment actually replaces the lower-boundary work operator.
Keep the same 5284 magnetic coordinates, H, upper boundary work and
incoming native data. Retain current degree 24, regional inner degrees
192/48, upper degree 384 with its independent equatorial tails, and the
same three native input knots and five output samples. Only the lower
current-field representation changes from degree 3072 to 6144. The upper
current field remains at 3072: its separate high-degree Green error must
not be silently mixed into an ionospheric refinement.

The 6144 table uses source quadrature 4096 and radial Green order 256,
including the exact logarithmic moments. Packed Fourier source moments
agree with the ordinary current projection to 3.9e-15 in a lower-degree
independent check. Contracting the new full table onto the four old
states/rates reproduces the previous separately computed contracted
table to 9.4e-16. Across all current columns, lower-boundary coefficients
through degree 3072 agree with the old table within 5.4e-12 in magnetic
gradient norm. These checks validate the coordinate expansion and
retained coefficients, not convergence of the newly added high-degree
tail or of the upper trace.

For each of the two load laws the updated work is

.. math::

   W_{\rm new}=W_{\rm old}
      -W_{I,3072,Q=800}+W_{I,6144,Q},
   \qquad
   W_I=-a^2\int K^T R K\,d\Omega.

Subtract the original lower quadrature, not a refined evaluation of
the old work. Otherwise the parent's quadrature error remains in the
new equations. Both Hall cross terms are retained; W is not symmetrized.
The reference equilibrium is solved again, and both reference and
response histories are integrated from this new initial condition.
Neither the field nor the state is adjusted to minimize a diagnostic
residual.

The loads in this experiment are exactly axisymmetric. Longitude work
can therefore be integrated in independent absolute-m sectors, keeping
both real phases and every magnetic coordinate. Quarter-phase field
rotation agrees to 4e-15. Before accepting this reduction, re-evolution
of the unmodified saved operator reproduces the FULL parent histories
within 3.6e-12 and rates within 3.0e-10 in peak-normalized magnetic-energy
norm. This is not removal of numerical eigenmodes or a general shortcut
for longitude-dependent conductance.

At Q=1600 the re-evolved histories differ from their parent by at most
1.01e-7 in that energy norm. Independently evaluated lower normal
Faraday residuals at the same twelve off-interface probes are:

.. list-table:: Lower Faraday RMS residual divided by normal-rate RMS
   :header-rows: 1

   * - Trajectory / lower field
     - Reference
     - Response
     - Correction
   * - Original solve / 3072
     - 0.2594%
     - 0.02428%
     - --
   * - Original solve / 6144 (evaluation only)
     - 0.1171%
     - 0.009963%
     - 0.001844%
   * - Re-solved / 6144, Q=1600
     - 0.1507%
     - 0.01286%
     - 0.002395%
   * - Re-solved / 6144, Q=3200
     - 0.1510%
     - 0.01288%
     - 0.002403%

Normal rates use the direct Newton integral, including footprint-line
sources, and the smooth finite-gap image. Tightening its tolerance from
1e-8 to 1e-10 changes a normal-rate sample by at most 6.2e-22 T/s, versus
residual RMS values about 1.8e-15 T/s at Q=1600; the corresponding normal
quadrature change at Q=3200 is below 1.2e-21 T/s. Halving the electric
curl's angular difference step from 1.25e-5 to 6.25e-6 radians changes
the Q=1600 reference relative residual by less than 6e-8. The new
footprint E_phi RMS jumps at Q=3200 are 11.60/9.44/2.16 nV/m in the
north and 10.75/13.30/2.59 nV/m in the south
(reference/response/correction). The original values were
13.72/11.11/2.62 and 12.63/15.74/3.14 nV/m respectively.

Doubling the work quadrature changes the histories by at most 1.7e-8
in peak-normalized magnetic-energy norm. Its effect on the off-interface
Faraday residuals is about 0.2% of those residuals, much smaller than
their change from the parent solve. This is quadrature stability at the
tested field/state resolution, not convergence of that resolution.

An independent Q=3200 integral applied to the Q=1600 history gives
retained inner-work dual residuals 3.42e-6 and 1.47e-7 for reference
and response respectively. Compare 3.98e-4 and 4.43e-5 when merely
evaluating the unmodified history with the 6144 field. The retained
equations are now much closer to the independently evaluated work,
but are not reported as exact. Independent SH tests through degree
1536 still have nonzero residuals outside the retained regional tests.

Thus the actual finer solve improves on the original 3072 solve, but its
local residual is larger than merely evaluating the old trajectory at
6144 suggested. The latter trajectory did not satisfy the finer work
equations. A Galerkin solve enforces its retained work tests, not minimum
error at these independent probes. Small history changes do not certify
Maxwell consistency. The remaining footprint jumps and pointwise
residuals must stay visible; this experiment neither completes the
curved-model validation nor establishes that every remaining defect is
only numerical.

The local audit checkpoints are
``/private/tmp/native-inner6144-work1600-assembly.npz`` and
``/private/tmp/native-inner6144-work3200-assembly.npz``; both record the
parent, fine table, work quadrature and replay checks. Their upper field
still uses the original table. The experiment driver is
``/private/tmp/resolve_fine_inner_boundary.py``. These are native
validation artifacts, not new defaults or an enabled curved Simulation
mode. The focused boundary/normal-trace regressions pass on NumPy/JAX
(104 passed, 24 expected CPU-diagnostic skips).

.. _gap-regional-state-refinement:

Independent refinement of the ionospheric potential space
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Keep current-field degree 6144 at the lower boundary, degree 3072 at the
upper boundary, cap degree 48, current degree 24, all native input knots,
the upper equatorial enrichment and both load laws unchanged. Increase
only the closed-region potential degree. These are nested functions in
physical coordinates; their actual gradients and interface jumps are
not projected back into the harmonic continuation. Every candidate
starts from its own newly solved reference equilibrium and re-evolves
both total histories.

For this comparison both boundary-work integrals are assembled directly,
rather than recovered as H times a saved generator. Lower work uses
quadrature order 3200 and upper work retains order 800. The fixed
axisymmetric loads permit exact Fourier integration with both real
phases. The native incoming E--B combination is integrated in these same
phases; no input is re-fitted. A fresh degree-192 replay agrees with the
previous full native histories within 9.3e-11 in peak-normalized magnetic
energy norm. Its largest rate difference is 1.32e-8 at the instantaneous
response-load switch; the final-rate differences are below 2.5e-11.

The independent normal-rate integral and differentiated physical sheet
law give the following twelve-probe results:

.. list-table:: State refinement at fixed current-field resolution
   :header-rows: 1

   * - Closed potential degree
     - Reference Faraday residual
     - Response Faraday residual
     - Northern reference / response E_phi jump RMS
     - Southern reference / response E_phi jump RMS
   * - 192
     - 0.1509%
     - 0.01288%
     - 11.59 / 9.45 nV/m
     - 10.78 / 13.25 nV/m
   * - 288
     - 0.06274%
     - 0.005788%
     - 4.46 / 3.64 nV/m
     - 4.15 / 5.10 nV/m
   * - 384
     - 0.05801%
     - 0.005430%
     - 1.96 / 1.60 nV/m
     - 1.84 / 2.24 nV/m
   * - 512
     - 0.07847%
     - 0.007035%
     - 0.543 / 0.452 nV/m
     - 0.530 / 0.638 nV/m

The Faraday percentages are residual RMS divided by the corresponding
total normal-rate RMS, not errors relative to their difference. All
footprint jumps are exact one-sided limits of the represented functions.
No continuity constraint, smoothing, post-solve adjustment or new physical
term is introduced. The sharper decrease in footprint jumps than in the
off-interface residual is important: they are distinct convergence tests.
At degree 512 all four total-field jumps are below 0.65 nV/m, but the
off-interface residual rebounds. This is **not** monotonic strong
convergence, and degree 512 is not labelled uniformly more accurate than
384. Oscillatory local errors and overlapping field/state truncations
must be separated by joint refinement and independent spatial norms.
The rebound alone does not identify its cause or demonstrate a change
of the physical model is needed.
It is not explained by the diagnostic difference step: halving that
step from 1.25e-5 to 6.25e-6 radians changes the degree-384 and degree-512
reference relative residuals by only 1.5e-8 and 6.4e-8 respectively,
against their difference of about 2.05e-4. Tightening direct-normal
quadrature to 1e-10 changes the degree-512 normal-rate samples by less
than 3.6e-22 T/s; its remaining absolute residual RMS is about
9.5e-16 / 1.01e-15 T/s for reference / response.

Energy and state refinement are checked separately. At degree 384,
raising the surface-current energy quadrature from 2048 to 3072 gives
relative generalized metric eigenvalues between -3.30e-4 and 1.49e-4
over every retained potential direction. Re-solving with that finer
metric changes total histories by at most 6.4e-11 in magnetic-energy
norm and changes the reference probe residual from 0.0580114% to
0.0580127%. The response startup rate is more sensitive (1.32e-5 in
peak-normalized energy norm), but its final-rate difference is below
1.8e-11. These distinctions must not be replaced by a single claim of
energy convergence. Quadrature estimates for the independent normal
integral are also refined separately.

The degree-512 unforced work passes an all-direction energy check:
the largest eigenvalues of :math:`A_E+A_E^T` in energy coordinates
are -0.02198/s and -0.02228/s for the reference and response loads.
This is contraction of the full finite-space energy, not merely negative
eigenvalues of a nonnormal generator or decay along one trajectory. It
does not bound spatial truncation or validate the inertia-free timescale
approximation.

Independent Q=6400 integration of the degree-384 solution's lower work,
twice its assembly quadrature, gives dual residuals 2.82e-8 and 6.06e-9
for reference and response. Independent SH tests through degree 1536
also improve: in degrees 769--1536, residual RMS values are
1.71e-16 and 1.78e-16 T/s, compared with 1.26e-15 and 1.29e-15 for the
previous degree-192 solve. The low-degree 1--192 residuals are about
7e-18 T/s. These tests are not a bound on the untested high-degree tail.
The degree-512 check at Q=3200 gives retained-work dual residuals
3.10e-8 / 6.34e-9. Its SH residual RMS values in degrees 385--768
decrease to 2.98e-17 / 3.09e-17 T/s, and in degrees 769--1536 to
1.53e-16 / 1.60e-16 T/s. Thus these broader spatial checks continue to
improve despite the twelve-probe rebound. Q=6400 was checked for the
degree-384 candidate; it is not claimed as a second quadrature check
of the degree-512 candidate.

Bulk convergence is much less demanding: the degree-192 and degree-512
total histories differ by at most 1.8e-10 in the largest physical energy
metric, with bitwise-identical native input arrays. This does not bound
the derivative or one-sided trace errors above. Degree 512 uses energy
quadrature 3072; the all-direction energy-refinement comparison was
performed at degree 384, not claimed for every new degree-512 direction.

This establishes that part of the previously unresolved ionospheric error
is a potential-space limitation, without changing the physical equations.
It does not prove that every remaining error is numerical or establish
uniform accuracy near separating sheets. The upper/current/volume
representations remain independently limited, and the ordinary curved
Simulation guard stays in place.

The driver and native checkpoints are under
``/private/tmp/refine_native_regional_space.py`` and
``/private/tmp/native-regional*-B6144-Q3200*``. The repository regression
for nested regional functions now independently reduces closed degree,
cap degree, and both together, checking their continuation, physical
gradient, energy tail and one-sided jumps on NumPy and JAX.
The focused regression run gives 108 passed and 24 expected
CPU-diagnostic skips. These remain validation runs, not new defaults.

.. _gap-joint-field-trace-refinement:

Separating magnetic-field and potential-space errors
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The next comparison varies the lower current-field degree independently
of the closed potential degree. Every solve uses the same degree-512
parent magnetic metric, integrated at order 3072, restricted to its
exact nested potential coordinates. Cap degree 48, the current space,
upper load and representation, native inputs, and held-input times remain
fixed. Both equilibria and histories are re-solved, not merely sampled
with a different evaluator. The reference equilibrium also initializes
the changed-load response, as in the previous experiments.

The lower work is integrated at order 3200. Starting from the directly
assembled work, changing the magnetic evaluator replaces its physical
current map K by K+dK. The update is exactly

.. math::

   -(K+dK)^T R(K+dK)+K^T R K
       =-K^T R\,dK-dK^T R K-dK^T R\,dK.

Both Hall cross terms are retained; R is not assumed symmetric. This
is reassembly of the same sheet law, not subtraction of a measured
Faraday residual. The upper work, forcing and energy are unchanged.
Real Fourier phases are integrated exactly for these axisymmetric loads.

Using the direct Newton normal-rate integral and the twelve original
off-interface probes gives:

.. list-table:: Independently varied field and potential resolutions
   :header-rows: 1

   * - Closed potential degree
     - Lower field degree
     - Reference Faraday residual
     - Response Faraday residual
     - Largest total footprint jump
   * - 192
     - 3072
     - 0.26416%
     - 0.024720%
     - 15.72 nV/m
   * - 384
     - 3072
     - 0.31002%
     - 0.028195%
     - 5.03 nV/m
   * - 512
     - 3072
     - 0.28932%
     - 0.026564%
     - 3.27 nV/m
   * - 192
     - 6144
     - 0.15089%
     - 0.012882%
     - 13.25 nV/m
   * - 384
     - 6144
     - 0.058006%
     - 0.005430%
     - 2.24 nV/m
   * - 512
     - 6144
     - 0.078466%
     - 0.007035%
     - 0.64 nV/m
   * - 192
     - 12288
     - 0.100294%
     - 0.008381%
     - 13.92 nV/m
   * - 384
     - 12288
     - 0.017396%
     - 0.001536%
     - 3.11 nV/m
   * - 512
     - 12288
     - 0.025091%
     - 0.002166%
     - 1.56 nV/m

The percentages divide the probe residual RMS by each total solution's
normal-rate RMS. They are not whole-surface error bounds. At fixed
potential degree 384, doubling field resolution reduces the reference
residual by a factor of 5.3. Increasing only the potential degree at
field degree 3072 does not do so. Thus the earlier nonmonotonic local
residual cannot be interpreted as a test of potential resolution alone.

The degree-12288 table increases source quadrature from 4096 to 8192,
with Green order 256. Before using it, compare its retained coefficients
with the older tables separately from the added harmonics. Over all
current columns, the maximum lower gradient-norm discrepancy through
degree 3072 is 3.19e-9. On the frozen native degree-512 solutions, the
lower field change through degree 6144 is only 1.26e-12 relative, and
the induced curl change at the original probes is below 1.61e-22 T/s
RMS. This is negligible compared with the measured lower residuals.
The upper table is different: its retained column discrepancy reaches
3.42e-5, and the frozen native curl change is 3.18e-16 T/s RMS. The
upper table is therefore **not** replaced in this lower-only experiment.
The coefficient diagnostic is
``/private/tmp/check_joint_table_change.py``. An independent sheet-Green
order 600-to-1200 comparison at degree 12288 changes the sheet gradient
coefficients by at most 1.95e-10 relatively in the tested degree bands;
this does not establish convergence of the volume-source Green table.

The degree-12288, potential-degree-384 solve reduces the original-probe
reference residual by a further factor of 3.3. Its additional 24-probe
reference/response residuals are 0.097588% / 0.025557%, also smaller
than their degree-6144 counterparts. The largest footprint jump instead
increases from 2.24 to 3.11 nV/m. These measures must remain separate:
neither the original probes nor any one interface jump certifies uniform
convergence.

At potential degree 512, the finer field reduces the original-probe
reference/response residual RMS to 3.05e-16 / 3.12e-16 T/s. The separate
24-probe residuals instead increase from 0.051870% / 0.013926% to
0.060268% / 0.015858%; their maximum absolute errors are
8.09e-15 / 9.98e-15 T/s. Within the degree-12288 field calculation,
increasing potential degree 384 to 512 improves these additional probes
and halves the largest footprint jump, but worsens the original-probe
norm. This remains nonmonotonic sampled convergence, not a uniformly
resolved solution. In particular, the very small degree-6144 footprint
jump is not a converged value simply because it is smaller.

The refined degree-512 solve still passes the all-direction energy test:
the largest reference/response eigenvalues of A_E+A_E^T are
-0.021979/s and -0.022280/s. No unstable directions are removed to obtain
that result. Tightening direct-normal quadrature changes its probe values
by less than 3.4e-22 T/s. Successive halving of the curl difference step,
1.25e-5 to 6.25e-6 to 3.125e-6 radians, changes a sample by at most
5.1e-18 T/s. The latter changes are not monotonic at these small steps;
the finer samples exhibit numerical noise, not evidence for further
digits of residual accuracy. Neither diagnostic accounts for the
remaining 3e-16 T/s RMS discrepancy.

An independent cap-degree 48-to-96 re-solve, keeping closed degree 384
and field degree 6144 fixed, changes the reference residual from
0.058006% to 0.057945% and the response from 0.005430% to 0.005423%.
It does not remove the plateau. The largest footprint jump increases
from 2.24 to 3.32 nV/m, so this cap refinement is not selected as a
uniform improvement. Neither trace jumps nor point residuals are
guaranteed to decrease in every nested Galerkin space.

An independent potential-energy quadrature check increases order 3072
to 4096 at closed degree 512. Over all potential directions, the
relative metric change lies between -1.13e-4 and 4.74e-5. Re-solving
with that metric changes the twelve-probe reference residual only from
0.078466% to 0.078474%, and the response from 0.0070350% to 0.0070353%.
This particular plateau is not explained by the potential-energy
quadrature. The check does not refine the separate current-volume
energy or establish convergence of the entire magnetic metric.

Twenty-four additional probes approach both footprints from either side,
using cap flux fractions 0.04, 0.16, 0.36, 0.64, 0.90 and 0.98 and closed
fractions 0.01, 0.04, 0.16, 0.36, 0.64 and 0.90. Northern and southern
points use independently varied longitudes. With field degree 6144,
increasing closed potential degree 384 to 512 reduces their reference
residual from 0.12795% to 0.051870%, and their response residual from
0.033707% to 0.013926%. The maximum absolute residual decreases from
1.69e-14 / 2.09e-14 T/s to 7.54e-15 / 9.21e-15 T/s. Cap-probe residuals
are almost unchanged; the improvement occurs in the closed region.
These are additional sampled norms, not global or uniform bounds.
They improve while the original twelve-probe norm rebounds, so neither
sample set alone determines whether the spatial error is converging.

At closed degree 512, doubling independent work quadrature to 6400 gives
dual residuals 6.76e-8 / 8.93e-9. The degree-769--1536 SH Faraday residual
RMS is 1.41e-16 / 1.47e-16 T/s; finite bands still do not bound the tail.
The full seven-longitude integration and an independent analytic Fourier
integration agree within 1.73e-21 T/s in every tested curl coefficient.
The latter also reconstructs the physical E at arbitrary longitudes
within 1.5e-14 relative difference. It retains both real phases and
reduces repeated field evaluation, without assuming axisymmetric fields.
Only the conductance/load coefficients are axisymmetric in this replay.
Its driver is ``/private/tmp/check_joint_weak_fourier.py``; the separate
spatial-probe check is ``/private/tmp/check_joint_spatial_probes.py``.

For field degree 12288 and potential degree 512, independent Q=6400
work integration gives comparable dual residuals 6.78e-8 / 8.97e-9.
The SH residual RMS in degrees 1--192 falls to
1.03e-18 / 1.20e-18 T/s, and in degrees 769--1536 to
1.18e-16 / 1.23e-16 T/s. Thus these finite-band whole-sphere checks
improve even though the additional point set does not. Doubling from
Q=3200 changes the high-band values by about 11%; their quadrature
sensitivity is retained, not reported as exact convergence.

Extending the independent SH tests to degree 3072 recomputes the normal
coefficients from the actual regional potentials, rather than padding
the old continuation with zeros. The original degree-1536 coefficients
are reproduced bitwise. At cap-root quadrature order 6400, the new
1537--3072 band has reference/response residual RMS
8.99e-16 / 9.43e-16 T/s for field degree 6144 and
8.67e-16 / 9.11e-16 T/s for field degree 12288. This larger band must
not be omitted from the assessment.

Those extended values are not yet quadrature-certified. Raising the
single-interval cap-root order to 8000 changes both fields' new-band
residuals to about 4.75e-15 / 4.99e-15 T/s, with retained-work dual
residuals about 2.60e-6 / 2.74e-7. A nominal order-12800 rule rounds a
cap node onto the discontinuous footprint and is rejected by the field
evaluator. No coordinate is displaced and no on-sheet trace is guessed
to force that check through. Ordinary cosine-coordinate quadrature
provides another comparison, but converges more slowly for the narrow
cap functions: its reference work defect decreases from 2.12e-2 at
order 3200 to 2.65e-3 at order 6400. These are quadrature-check defects,
not estimates of the model's physical error. None of these rules alone
establishes the quoted high-frequency accuracy.

A composite rule divides each of the four integration intervals into
four panels and applies order-3200 Gaussian quadrature in each panel.
The cap still uses its exact square-root coordinate and Jacobian. This
resolves interval interiors without pushing the nearest node closer than
in the representable single-panel order-6400 rule. Every interval and
weight is retained; no point shift, on-sheet substitution or field
smoothing is used. Independent solid-angle moments through sixth order
check its construction.

With this composite rule, the 1537--3072 reference/response residuals are
2.78e-16 / 2.88e-16 T/s for field degree 6144, and
1.43e-16 / 1.50e-16 T/s for field degree 12288. The corresponding
769--1536 band is 8.27e-17 / 8.47e-17 T/s versus
2.92e-17 / 2.98e-17 T/s. Retained-work dual residuals are about
1.18e-7 / 1.35e-8 for both fields. These are independent evaluations of
the saved solutions, not re-solved or corrected states. The driver
records the coordinate, panel count, quadrature order and test degree
separately, so these checks cannot be confused with assembly resolution.

Halving the composite order to 1600 per panel gives new-band residuals
2.60e-16 / 2.68e-16 T/s for field degree 6144 and
1.04e-16 / 1.08e-16 T/s for field degree 12288. Comparing coefficient
vectors, not merely their norms, gives a quadrature change of about
5.7e-17 / 6.0e-17 T/s RMS in this band for either field. That is about
20% of the coarser field's residual and 40% of the finer field's
residual. In some lower bands the quadrature change exceeds the finer
field's residual itself. Thus the field-refinement trend survives both
composite rules, but the small absolute residuals are not resolved to
the displayed digits, and the untested harmonic tail remains unbounded.
The independent integration/evaluation error must be controlled before
these weak checks can certify further spatial refinement. No failed,
under-resolved or nonmonotonic comparison is discarded to claim that
the curved native model is complete.

These runs use ``/private/tmp/joint_native_refinement.py``,
``/private/tmp/refine_native_regional_space.py`` and
``/private/tmp/assess_joint_native_refinement.py``; checkpoints and
individual probe results have the prefix ``/private/tmp/native-joint``.
No production defaults, smoothing, state constraints or load laws change.
Current degree 24, current-volume field degree 512 and the original
upper boundary representation are still fixed. This is not joint
convergence of every representation in the gap.
The independent regional-trace, current-boundary, manufactured closure
and residual-work regressions pass (98 tests, with both NumPy and JAX
where applicable).

.. _gap-angular-quadrature-check:

Distinguishing quadrature aliasing from a Faraday defect
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The next diagnostic fixes both saved native solutions and changes only
the independent boundary integration. It first tests a field whose
curl is known without a model solve. For an axisymmetric Schmidt
harmonic P_l(cos(theta)), prescribe

.. math::

   E_\theta=0,\qquad
   E_\phi=\frac{E_0}{\ell}\partial_\theta P_\ell(\cos\theta),
   \qquad
   \operatorname{curl}_S\mathbf E
     =-\frac{E_0(\ell+1)}{a}P_\ell(\cos\theta).

Take E_0=1e-3 V/m and l=6144 or 12288. All exact curl coefficients
through degree 3072 vanish. The electric field is evaluated using
SciPy's independent Jacobi derivative identity, while the weak test
gradients use Kompe. The much simpler degree-one field is also checked,
but cannot by itself expose high-frequency aliasing.

With 32 equal panels in each original integration coordinate and
order 400 per panel, the cosine-root cap rule gives spurious curl RMS
5.61e-10 and 5.95e-10 T/s in degrees 1537--3072 for these two unit
experiments. The same rule's smooth-field leakage is only 3.08e-20 T/s.
Thus an accurate area integral or low-degree field does not establish
adequate resolution of harmonic products. This is a manufactured
quadrature error, not the amplitude of an error in the native solution.

High-degree harmonics oscillate in theta, not uniformly in cos(theta).
Near a pole, equal cosine panels can contain too many oscillations for
their local Gaussian order. An alternative cap rule uses

.. math::

   \theta=\theta_h(1-t^2),\qquad
   \theta_h=\arcsin\sqrt{a/R},\qquad 0<t<1,
   \qquad
   d\Omega=2\theta_h t\sin\theta\,dt\,d\phi.

Mirror this rule in the south and retain the original closed-band
quadrature. A square-root footprint cusp becomes smooth in t, while
theta varies regularly near the pole. The Jacobian is exact; no
coordinate is shifted, field smoothed, weight discarded or integral
renormalized. Using the same 32 panels and order 400 reduces the two
manufactured high-band leakages to 1.44e-20 and 1.79e-20 T/s. This
isolates a numerical integration failure independently of the magnetic
model; it does not prove that all native residuals have this cause.

The existing ``dipole_boundary_grid`` now exposes this numerical choice
as ``cap_coordinate="angle"`` and a separate ``panels`` count. Its
default cosine rule is unchanged. No new grid class or automatic
resolution selection is introduced. Regression tests check solid-angle
moments, integrable cap cusps, both real harmonic phases, and the absence
of high-frequency curl leakage at a smaller reproducible resolution.
The native and manufactured diagnostic drivers reuse this implementation
instead of retaining their own copies of the grid construction.

At 32 angular panels and order 400, the native degree-512 potential
solutions have reference/response residual RMS in degrees 1537--3072 of
2.46e-16 / 2.53e-16 T/s with magnetic-field degree 6144, and
6.14e-17 / 6.30e-17 T/s with degree 12288. Both use the actual regional
normal-rate projection, not a zero-padded lower-degree continuation.
These values retain the roughly fourfold field-refinement improvement
under a rule that passes the independent high-frequency check. They are
finite-band residuals, not full surface or volume error bounds.

Doubling the angular panel count to 64, retaining order 400, gives:

.. list-table:: Fixed-state high-band check, degrees 1537--3072
   :header-rows: 1

   * - Lower magnetic-field degree
     - Reference residual RMS
     - Response residual RMS
     - Reference coefficient change
     - Response coefficient change
   * - 6144
     - 2.460e-16 T/s
     - 2.534e-16 T/s
     - 3.305e-19 T/s
     - 3.574e-19 T/s
   * - 12288
     - 6.140e-17 T/s
     - 6.297e-17 T/s
     - 3.305e-19 T/s
     - 3.574e-19 T/s

The last two columns are RMS norms of the **difference of coefficient
vectors**, not differences between residual norms. Across all five
tested bands, this change is below 0.6% of either degree-12288 total
solution's residual norm. In the high band it is about 0.14% for field
degree 6144 and 0.57% for degree 12288, compared with roughly 20% and
40% in the earlier four-panel cosine check. Both normal-rate projections
remain bitwise identical between these independent curl integrations.
The corresponding manufactured high-band leakages with 64 angular
panels are 4.43e-21 and 5.90e-21 T/s.

These comparisons make the finite-band field-refinement trend much
better resolved. They are not rigorous a-posteriori error bounds.
The retained-work dual residual norms change from approximately
1.36e-7 / 1.53e-8 to 1.43e-7 / 1.60e-8 for both magnetic resolutions;
their smallest digits are not claimed converged. More importantly,
neither the saved state nor its independently measured pointwise and
footprint-jump errors changes in this diagnostic-only comparison.
The current-volume field, upper boundary, unresolved harmonic tail and
singular weak-to-strong equivalence remain separate validation tasks.

The self-contained manufactured check now lives in the repository:

.. code-block:: bash

   python scripts/tools/check_boundary_quadrature.py --output boundary-quadrature.json

Its default comparison reproduces all three 32/64-panel rules above,
including degrees 6144 and 12288 against tests through degree 3072. The
JSON records radii, electric amplitude, source/test degrees, integration
rules, band definitions, units and timings. It requires no MAGE files or
temporary checkpoint. Re-running it confirms the reported high-band
leakages. This is diagnostic quadrature, not a solve or a new field fit.

The native driver remains ``/private/tmp/check_joint_weak_fourier.py``;
its full checkpoint chain is not yet a durable replay archive.
Coefficient comparisons are
recorded in ``/private/tmp/native-angular-quadrature-comparison.json``.
The updated grid, ribbon, closure and residual-work regressions give
210 passes with NumPy and JAX. The physical equations, assembled native
states, load law and production curved-workflow guard are unchanged.

.. _gap-fixed-width-footprint-check:

Direct fixed-width tests across the native footprints
-----------------------------------------------------

``scripts/tools/check_mage_footprints.py`` reads a saved regional native
history without rerunning its evolution. Unlike the whole-sphere harmonic
check above, it directly integrates the actual electric field against
localized tests crossing each footprint. The test half-widths are fixed
at 2 and 5 degrees before refinement; they are not a smoothing width
inserted into the model. At a=6500 km these are about 227 and 567 km.

For each real longitude phase through m=3, let f be that phase times
:math:`(1-\xi^2)^3` within the selected band and zero elsewhere. The
reported signed residual is

.. math::

   \mathcal R_f=
   \frac{\displaystyle\int f\dot b_r\,d\Omega
       -a^{-1}\int(\widehat r\times\nabla_\Omega f)\cdot E_I\,d\Omega}
        {\displaystyle\int|f|\,d\Omega}.

The two terms are recorded separately, for both total solutions and
their correction. No derivative of a sampled electric field is used.
The C2 tests retain interface contributions through integration by parts;
the discontinuous-field negative control above confirms their sign and
magnitude. Points outside both test supports need not be evaluated,
because f and its gradient are identically zero there.

The inner normal rate has its own independently refined representation:

.. math::

   \dot q_n=\frac{n(n+1)}{2n+1}\dot u_n
       +\frac{n^2}{2n+1}(a/R)^{2n+1}\dot u_n
       -n(a/R)^{n-1}\dot v_n.

The first term is the Newton single layer applied to the distributional
surface Laplacian of the regional potential. Its harmonic continuation
is refined without changing that potential's actual gradient in the
sheet electric law. The latter retains the current field and its analytic
singular tails. The rapidly decaying image terms retain the saved
degree-1536 continuation. Normal projection quadrature, normal degree
and electric integration order are distinct controls.

A manufactured saved history independently checks this whole diagnostic:
for :math:`u=U(t)\cos\theta`, v=0 and no current coordinates,

.. math::

   K_\phi=U\sin\theta/\mu_0,\qquad
   q=\frac{2+(a/R)^3}{3}U\cos\theta,\qquad
   \operatorname{curl}_S E_I=
       \frac{2\eta_P U}{\mu_0a}\cos\theta.

Choosing the corresponding analytic U-dot must make the two independently
evaluated weak terms cancel. This tests the lower-boundary diagnostic,
not a complete gap history or its upper closure.

Ordinary cosine panels converge slowly at the native square-root cusps:
at two-degree half-width, increasing their order from 64 to 128 to 256
changes the degree-12288 reference's largest measured residual from
1.19e-16 to 1.51e-17 to 1.91e-18 T/s. These values are not yet resolved
physical errors. The default footprint rule now uses
:math:`\mu=c_h+(\mu_{\rm edge}-c_h)t^2` on each side of the footprint,
with exact positive measure
:math:`|d\mu|=2|\mu_{\rm edge}-c_h|t\,dt`. It integrates the known cusp
without a displaced point, cutoff or fitted amplitude. Both coordinates
remain available for an independent comparison. Regression tests check
solid-angle moments and analytic cusp integrals on both sides.

At the final native time, 64820.01692924 s, the two previously re-solved
degree-512 regional histories give the following maximum absolute
residual over the fourteen fixed tests. Both use normal degree 3072,
normal-projection order 4096 and squared-distance integration order 512.
The table compares **magnetic-field refinement**, not changes in the test
width or input:

.. list-table:: Fixed-width lower Faraday residuals, T/s
   :header-rows: 1

   * - Test half-width
     - Lower current-field degree
     - Total reference
     - Total response
   * - 2 degrees
     - 6144
     - 1.39e-19
     - 1.76e-19
   * - 2 degrees
     - 12288
     - 1.61e-20
     - 1.91e-20
   * - 5 degrees
     - 6144
     - 1.09e-20
     - 1.23e-20
   * - 5 degrees
     - 12288
     - 3.35e-21
     - 2.12e-21

The norm of the degree-12288 two-degree residual vector divided by the
norm of its signed normal-rate vector is approximately 1.5e-8 for the
reference and 1.3e-9 for the response. This is a ratio of these fourteen
weak measurements, **not** a relative pointwise field or solution error.

There are two important accuracy qualifications. First, order 256 is
still insufficient for the degree-12288 five-degree test: it gives
1.20e-19 / 1.50e-19 T/s. Order 128 happens to look better, so one small
value is not evidence of convergence. Second, independently raising the
normal-projection order from 4096 to 8192 changes the two-degree signed
normal terms by up to 2.38e-22 / 4.56e-21 T/s. These are about 1.6% / 26%
of the corresponding residual-vector norms. The correction is still more
sensitive because common errors cancel. At five degrees, the corresponding
normal-projection changes are 3.90e-23 / 7.42e-22 T/s. The table therefore
establishes the magnitude and refinement trend, not all printed digits.

With projection order 8192, extending the normal degree from 3072 to 6144
changes the two-degree normal terms by at most 6.83e-22 / 1.44e-21 T/s;
at five degrees the changes are 1.53e-23 / 3.40e-23 T/s. These separate
checks distinguish normal-representation error from electric quadrature
and from the physical residual of the saved trajectory. None is subtracted
from the reported residual to make it vanish.
For normal degree 6144, doubling the electric integration order from 512
to 1024 changes every signed residual by less than 2.6e-23 T/s at two
degrees and 4.3e-24 T/s at five degrees, including the correction. Thus
the normal projection, rather than this final electric quadrature, sets
the larger measured diagnostic uncertainty. These are observed changes,
not certified error bounds.

Reproduce the finer diagnostic with the existing checkpoint and its
metadata-referenced current-field table:

.. code-block:: bash

   python scripts/tools/check_mage_footprints.py \
       /private/tmp/native-joint-B12288-D512-assembly.npz \
       --time-indices -1 \
       --normal-degrees 3072 6144 --normal-order 8192 \
       --quadrature-orders 512 1024 \
       --output native-footprint-validation.json

Omit ``--time-indices`` to check every saved time, including the left and
right rate limits at each interior input knot. The state is continuous;
the checkpoint stores the right rate, and the left rate follows exactly
from ``left_rate = right_rate + forcing_previous - forcing_current``.
This forcing is already in state-rate coordinates. No magnetic-metric
inverse, new evolution, finite differencing or interpolation is needed.
The final endpoint retains the last interval's left rate, not the unused
next input sample. Each report records the sample time, rate side and
input interval; signed arrays have axes ``(test, sample, state)``.
The manufactured audit includes a common early defect that cancels from
the correction and is absent at the final sample: both total histories
must still expose it. A separate analytic held-drive check verifies the
knot limits and selection of a single final sample.

The controlled comparison uses the same driver with field degrees 6144
and 12288, default normal degrees/order, and quadrature orders 256 and
512. ``--quadrature-coordinate cosine`` repeats the slower ordinary
Gaussian comparison. The reports retain every signed test, both total
solutions, their correction, the checkpoint metadata and numerical choices.

This supports a much better resolved **finite-scale** footprint balance
than the early ordinary-panel results suggested. It neither makes the
nonzero one-sided E_phi jumps vanish nor proves convergence in a complete
residual norm. Off-interface pointwise and volume checks, the singular
reconstruction theorem and the ordinary curved workflow remain separate.

This new audit assumes the saved experiment's zero neutral wind and
axisymmetric loads. Longitude-dependent resistance would require a
separately refined longitude quadrature and is explicitly unsupported
here. Both real longitude phases of the native magnetic state are retained.
The checkpoint and its current-field table remain required inputs; moving
the driver into the repository does not make their full temporary-file
provenance a durable native archive.

.. _gap-footprint-history-check:

Full-history footprint audit and the startup defect
---------------------------------------------------

The all-time audit retains the five saved times, including both limits at
the interior native knot, giving six rate samples per total history. It
uses the same 2- and 5-degree tests as the final-time check above. The input,
load, saved states and rates are not refitted or evolved again.

For comparison across all refinements, fix each test's dimensional scale
to the larger peak absolute normal-rate or curl term in the degree-512,
cap-48, field-12288 pilot, using normal degree 6144, projection order 8192
and electric order 1024. Reference and response retain separate scales;
the correction uses the larger of those. Thus neither each instant nor
each new resolution acquires a more favourable denominator.

At the conductance step, t=64800.45905135 s, the cap-48 pilot's two-degree
aggregate response residual is only 0.0543% of the peak physical-term
norm. Its southern sine-m=2 test instead has residual 6.96041e-14 T/s
against a fixed scale 2.467635e-12 T/s: **2.82068%**, above the 0.1%
per-test residual target. Later saved samples, including both rate limits
at the native knot, have much smaller errors. The final-time check and a
single aggregate norm would both miss this failure.

.. list-table:: Startup southern sine-m=2 residual, two-degree test
   :header-rows: 1

   * - Closed potential degree
     - Cap degree
     - Lower current-field degree
     - Residual, T/s
     - Fraction of the fixed test scale
   * - 512
     - 48
     - 6144
     - 6.96041e-14
     - 2.82068%
   * - 512
     - 48
     - 12288
     - 6.96041e-14
     - 2.82068%
   * - 384
     - 48
     - 6144
     - 5.54663e-14
     - 2.24775%
   * - 384
     - 48
     - 12288
     - 5.54663e-14
     - 2.24775%
   * - 384
     - 96
     - 6144
     - 6.23088e-16
     - 0.02525%

These are measurements of previously re-solved histories, with normal
degree 6144, projection order 8192 and electric order 512. The cap-48 and
cap-96 degree-384 histories have identical saved native inputs, timestamps,
load and current-field resolution. Their assembly metadata differ only in
cap degree and the maximum closed degree used by their assembly driver;
both selected solutions use closed degree 384. This supports a cap-space
origin for a substantial part of the startup error, not a change in the
boundary law. Increasing closed degree alone is nonmonotonic here.

For the cap-48 degree-512 history, changing electric integration order
512 to 1024 changes the offending residual by only 3.05e-23 T/s; changing
normal-projection order 4096 to 8192 changes it by 5.63e-20 T/s. Raising
normal degree 3072 to 6144 changes it by 7.39e-17 T/s. These checks do not
account for the 6.96e-14 T/s defect. The reference equilibrium's nearly
zero initial rate is not used as an instantaneous divisor.

For the cap-96 candidate, independently repeat normal degrees
1536/3072/6144, normal-projection orders 2048/4096/8192, and electric
orders 256/512/1024. For each test and sample, let u be the sum of the
larger of the last two absolute increments in each of these three
diagnostics, as specified in :doc:`gap_validation`. Projection-order
comparisons hold normal degree 6144 and electric order 512 fixed;
normal-degree comparisons use projection order 8192 and electric order
1024. Keep the same pilot scales defined above.

.. list-table:: Cap-96 maximum (absolute residual + u) / S, all saved samples
   :header-rows: 1

   * - Test half-width
     - Total reference
     - Total response
     - Correction
   * - 2 degrees
     - 0.0000323%
     - 0.03056%
     - 0.03056%
   * - 5 degrees
     - 0.00000195%
     - 0.01919%
     - 0.00999%

The largest u/S is 0.00532% at two degrees and 0.00164% at five degrees,
below the 0.01% diagnostic allowance. Thus the candidate meets both
numerical budgets for **this finite subset**: fourteen tests per width,
all six saved rate samples and both totals plus their correction. The
five-degree response's limiting test is northern cosine-m=3 at startup,
not the southern sine-m=2 test. These empirical increments are not a
rigorous remainder bound. This does not test all the additional latitude
kernels and longitude orders in the full acceptance contract.

The assembled magnetic-energy norm changes very little under the controlled
cap refinement: at the saved times, the maximum relative differences are
4.05e-11 for the reference, 5.05e-11 for the response and 4.13e-10 for their
correction, using the cap-96 metric and each history's peak norm. These
are finite-metric comparisons, not independent volume energy integrals.
They illustrate why history agreement alone missed the startup rate defect:
small magnetic-energy changes need not imply small boundary derivatives.

The cap-96 result is a **local improvement, not a passed release**. Its
off-interface final-time residuals barely change, and its previously
reported maximum footprint jump increases from 2.24 to 3.32 nV/m. A smaller
weak startup residual cannot waive those separate measurements. The
instantaneous load change also remains a numerical test, not a slow-driving
physical prediction. Do not remove the initial sample, ramp the load, or
increase the error scale to make this case pass.

Reproduce the full pilot audit:

.. code-block:: bash

   python scripts/tools/check_mage_footprints.py \
       /private/tmp/native-joint-B12288-D512-assembly.npz \
       --normal-degrees 3072 6144 --normal-order 8192 \
       --quadrature-orders 512 1024 \
       --output native-footprint-history.json

The controlled cap comparison uses
``native-joint-B6144-D384-assembly.npz`` and
``native-joint-C96-B6144-D384-assembly.npz`` with the same arguments.
For the cap-96 candidate, use ``--normal-degrees 1536 3072 6144`` and
``--quadrature-orders 256 512 1024`` at normal order 8192. Repeat at
normal orders 2048 and 4096 with electric order 512 to isolate projection
quadrature. All reports save individual signed terms and sample-side
metadata; no residual is subtracted from the solution.

The next representation test must retain independent cap and closed
resolution and recheck **both** transient weak balance and the interface
traces. Neither an extra exterior state nor fitted damping has been
introduced. This audit does not complete volume reconstruction, the longer
native window, or the ordinary curved workflow.

What remains for dipole/MAGE coupling
-------------------------------------

The required magnetic state includes local field-line current coordinates,
with one current amplitude per connected segment. Closed segments share an
amplitude between hemispheres; cap segments are independent until an
explicit exterior boundary response couples them. Global current balance is
a physical constraint, not an automatically adjusted input.

The retained mapping equation is

.. math::

   e_i(s_2)-e_i(s_1)=-\frac{d}{dt}
      \int_{s_1}^{s_2}\mathbf b\cdot
      (\partial_s\mathbf x\times\partial_{q^i}\mathbf x)\,ds.

The full evolving magnetic field, including its potential part, contributes
to this ribbon flux. Closed segments use the two ionospheric sheet laws;
cap segments use the sheet law and an upper boundary response. No exterior
density, momentum or pressure state is required for a prescribed boundary
operator.

Before enabling the curved ``Simulation`` mode, use the fixed budgets and
measurements in :doc:`gap_validation` for the following remaining work:

* Bring the remaining **ionospheric trace** error within those budgets.
  Independently refine
  the current-boundary evaluator and regional potential space, retaining
  both total solutions in the normal-Faraday and footprint E_phi jump
  checks. Stabilize the independent high-frequency work integration too:
  a small residual at one quadrature order is not an acceptance test.
  The volume mapping transports the nonzero seed residual; it
  cannot repair it. The latest upper enrichment addresses a different
  trace. Small history differences and energy contraction alone are not
  sufficient acceptance criteria.
* Extend the resolved native replay beyond this three-knot, m<=3 fit and
  the instantaneous load-change experiment. The present native response
  includes latitude-dependent conductance; small synthetic workflows also
  exercise longitude-dependent conductance. Keep the input coverage,
  frame, stationary background, magnetic reconstruction and ideal-trace
  discrepancies explicit. The drive is one incoming E--B combination;
  sampled native Br must not become an additional independent clamp.
* Carry the inner and upper magnetic traces and connected-current
  coordinates through the ordinary input, evolution, result and restart
  workflow. Save their geometry, coordinate convention and continuation
  explicitly. Existing radial-only or algebraic-FAC states cannot be
  silently reinterpreted as this larger dynamical state.

The selected weak model permits separating sheets, not uniformly smooth
pointwise FAC at the cap/closed junction. Its finite-field and integrated
current interpretation must remain visible. The older finite-cell/SH
and smooth-current-potential studies above are comparisons, not equivalent
interchangeable implementations of the now tested continuous-current,
regional-potential space.

A boundary response can incorporate nonlocal coupling or temporal memory
without an exterior volume solver. The selected local law already states
the exterior approximation. The demonstrated errors motivate further
spatial-accuracy and closure checks before completing state integration;
they do not yet demonstrate a need for exterior fluid dynamics. A
nonlocal or frequency-dependent exterior would be a separately justified
change of physical model.

Finally, neglecting gap inertia is a timescale approximation. For the
Hall-free radial FAC mode its relaxation time is
:math:`d/(v_{A,M}+\eta_P/\mu_0)`. **If** the gap speed also equals the
boundary speed :math:`v_{A,M}`, this is no longer than the gap transit time
:math:`d/v_{A,M}`. In general, the exterior load does not determine the
interior transit time :math:`t_{A,\rm gap}=\int ds/v_{A,\rm gap}(s)`.
Estimating that travel time requires a gap speed profile or bound, including
any selected Boris modification. Such information is not required to close,
solve or numerically validate the inertia-free model. Its role would be to
quantify the physical approximation: the transit time should be short
relative to the forcing and response timescales of interest. Resolving a
fast transient numerically does not validate that physical approximation.

The native convergence experiment's instantaneous conductance change is
a numerical step-response test, not a physically slow switch. Physical
interpretation requires a justified rise time or restriction to times
after the unresolved propagation transient. Neither the output cadence
nor a refined numerical timestep supplies that missing timescale.

.. _gap-startup-compatibility:

Full-history interface and volume checks: initial compatibility
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``scripts/tools/check_mage_gap_history.py`` checks the same saved
regional histories at every output and both rate limits of an interior
held-input knot. No state, input fit, constitutive law or evolution
operator is changed. The analytic footprint check has no derivative
step or harmonic continuation cutoff. The optional volume check uses
the actual ideal sheet law and the full magnetic rate in ribbon
induction, then independently differentiates in r, theta and phi.

There is a specific limitation to the instantaneous load-switch test,
beyond the previously measured weak-footprint discretization error.
Write b for the increasing-theta jump of the current field's azimuthal
component and g for the jump of :math:`\partial_\theta u`. At a footprint,

.. math::

   [K_\theta]=-b/\mu_0,\qquad [K_\varphi]=-g/\mu_0,
   \qquad
   [E_\varphi]=(\eta_H h_r b-\eta_P g)/\mu_0.

The paired and independent half-sheet coordinates give exactly

.. math::

   b_N=(\beta_{\rm paired}-\beta_{\rm half})/\sqrt{a/R},
   \qquad
   b_S=(-\beta_{\rm paired}-\beta_{\rm half})/\sqrt{a/R}.

Here each beta retains its real Fourier phase; absent half-sheet phases
contribute zero. The nonsingular current field and the analytic singular
potential gradients add no finite jump of B-phi. These are trace formulas,
not a fit to a narrow pair of displaced evaluation points.

Suppose an old compatible state has
:math:`g=(\eta_{H,0}/\eta_{P,0})h_r b`. Keeping that magnetic state at an
instantaneous switch gives the new right-hand trace

.. math::

   [E_\varphi]_{1,0^+}
      ={h_r b\over\mu_0}
       \left(\eta_{H,1}
             -\eta_{P,1}{\eta_{H,0}\over\eta_{P,0}}\right).

Common scaling of both conductances preserves this compatibility.
Changing their ratio generally does not. The pilot changes
:math:`\Sigma_H/\Sigma_P` from 3/5=0.6 to 2.25/6.25=0.36. The
continuous latitude profile multiplies both conductances equally and
cannot remove that ratio change. A small old trace error contributes
additionally by :math:`(\eta_{P,1}/\eta_{P,0})[E_\varphi]_0`.

For closed degree 384 and lower-current field degree 6144, the longitude
RMS jump in the **total response** is:

.. list-table:: Analytic electric jumps, not a field-value smoothing test
   :header-rows: 1

   * - Cap degree
     - Initial north (mV/m)
     - Initial south (mV/m)
     - Largest later saved RMS (nV/m)
   * - 48
     - 0.186400693
     - 0.255060155
     - 2.26342
   * - 96
     - 0.186400697
     - 0.255060165
     - 3.34989

The initial jump is thus effectively unchanged by cap refinement. It
is not the same phenomenon as the smaller later jump, which also does
not improve monotonically in this comparison. The response and reference
magnetic states start identically; the electric traces differ because
their sheet laws differ. The first later saved time is about 4.777 s,
so those snapshots alone cannot resolve the initial adjustment.

The finite-trace surface identity contains
:math:`[E_\varphi]\delta(\theta-\theta_c)/a` in the radial curl. A
bounded, ordinary initial normal-field rate cannot cancel it. Therefore
the unchanged old equilibrium is not compatible with a **classical
initial response under the new load**. Refining a finite magnetic space
does not change that algebraic fact at the instant of the switch.

This bracket is a **spatial** jump across the footprint, not a temporal
jump across the load switch. A finite temporal step in E is admissible:
integrating Faraday in time gives

.. math::

   \mathbf b(t)-\mathbf b(0)
     +\nabla\times\int_0^t\mathbf E(s)\,ds=0.

If the integrated curl tends to zero in the relevant weak topology,
b remains continuous there. No continuity of E or bounded classical
initial derivative is required. For a fixed finite magnetic space,
the sheet current K is a fixed linear function of b's coordinates,
so it also remains continuous. A constitutive change alters E=RK,
not K instantaneously. This argument does not prove pointwise current
continuity at a singular interface in an infinite-resolution limit;
that requires the appropriate trace convergence. A prescribed input
that itself imposes a magnetic discontinuity would need a separate
compatibility check.

This does not by itself disprove a weak initial-value evolution. In
semigroup language, continuous energy-space evolution and a classical
initial derivative have different domain requirements; see
`Johnson's semigroup notes, section 3.1
<https://matjohn.ku.edu/sites/matjohn/files/files/Math951Notes_Ch6A.pdf>`_.
That general distinction does not prove the singular electric-field
reconstruction for this model. For this specific experiment a proposed
weak startup must demonstrate time-integrated Faraday including the
unchanged initial state, positive-time interface compatibility and
spatial convergence of the shrinking initial layer. Merely omitting
t=0, imposing an interface constraint on the old state, ramping the
load or invoking a semigroup theorem is not that demonstration.

``scripts/tools/check_mage_startup.py`` replays the first held interval
at explicit short offsets using the saved generators and forcing. It
retains exactly disconnected matrix blocks and changes coordinates
with the positive magnetic metric, but discards no small coupling or
eigenmode. A dense affine exponential is used for these stiff saved
blocks; a Taylor exponential action was stopped because it was too
slow. Neither the numerical method nor its constant-coordinate scaling
adds a physical relaxation or changes the initial state.

The resolved positive-time comparison gives the following total-response
RMS jumps. Conductances, forcing, current field and closed degree are
unchanged; only the already re-solved cap space differs.

.. list-table:: Early layer, RMS E-phi jump in nV/m
   :header-rows: 1

   * - Offset (s)
     - North, cap 48
     - North, cap 96
     - South, cap 48
     - South, cap 96
   * - 0.000001
     - 184721
     - 180131
     - 251418
     - 241730
   * - 0.0001
     - 66671.0
     - 82133.7
     - 39543.8
     - 87814.7
   * - 0.001
     - 5331.99
     - 427.029
     - 17748.1
     - 4081.63
   * - 0.01
     - 447.013
     - 4.78395
     - 1968.18
     - 11.0342
   * - 0.1
     - 29.5006
     - 2.24138
     - 9.49302
     - 3.52746
   * - 0.5
     - 1.54280
     - 2.21660
     - 2.29672
     - 3.49458

There is a rapidly decaying numerical initial layer, not a persistent
0.2 mV/m jump throughout the history. Refinement strongly reduces its
amplitude at 0.01 s, but not monotonically at every earlier time. Nor
does it improve the later few-nV/m floor in this pair of spaces. These
two resolutions do not establish a limiting zero jump at every positive
time, convergence of the time-integrated singular source, or a physical
millisecond response when propagation has been omitted. A third cap
resolution and an independent space-time weak balance are still needed.
The reference should remain stationary within this first held interval.
Its replayed pointwise jump changes by at most 0.000121 nV/m for cap 48
and 0.000619 nV/m for cap 96. These roundoff-level replay changes are
small compared with the listed jumps, but are recorded rather than
assuming that a matrix exponential or saved generator is exact arithmetic.

Reproduce the analytic full-history check and the optional volume audit:

.. code-block:: bash

   python scripts/tools/check_mage_gap_history.py \
       /private/tmp/native-joint-C96-B6144-D384-assembly.npz \
       --output native-gap-history.json --volume

   python scripts/tools/check_mage_startup.py \
       /private/tmp/native-joint-C96-B6144-D384-assembly.npz \
       --output native-startup.json \
       --offsets 0 0.000001 0.00001 0.0001 0.001 0.01 0.1 0.5

For independent volume refinements, repeat the first command with
``--theta-intervals 384`` and separately ``--normal-degree 3072``.
The latter evaluates the same potential coordinates with a finer
harmonic continuation, not a newly evolved state. The saved continuation
is degree 1536; the refined projection uses order 8192. All four volume
probe coordinates are fixed, and all component/point/time/total axes
and signed dimensional terms are retained in the reports. The state
space, current-field table and its radial interpolation remain other
independent approximation controls, not silently converged quantities.

The completed cap-96 volume comparison retains all six time-sided samples
and both totals. Source order is 128, ribbon order is six per interval,
and the derivative step is 1e-4. The fixed probes are
:math:`(r/10^6,\theta,\varphi)=(7.2,25,17), (7.8,75,73),
(8.6,100,153), (7.6,155,291)`, in metres and degrees. They are off the
interfaces; they do not test their distributional jump conditions.

For interpreting this comparison only, freeze a **component- and
probe-specific** scale from the first report,

.. math::

   S_{cpk}^{*}=\max_s\left(
      |\dot b_{cp sk}|, |(\nabla\times E)_{cp sk}|\right),

where k denotes the reference or response and s the saved time side.
Use these same scales for both refinements. They are nonzero here and
are retained by the reports' signed field arrays. They are exploratory
scales from this candidate, not a replacement for the release contract's
frozen pilot scales or a claim that its uncertainty gate has passed.

.. list-table:: Largest absolute Faraday component divided by its fixed scale
   :header-rows: 1

   * - Normal continuation / angular ribbon intervals
     - Reference, all times
     - Response, all times
     - Response, later saved times
   * - 1536 / 192
     - 0.080999%
     - 129.903%
     - 0.005866%
   * - 1536 / 384
     - 0.080999%
     - 129.903%
     - 0.005867%
   * - 3072 / 192
     - 0.077892%
     - 263.972%
     - 0.010106%

Doubling the angular ribbon intervals changes the absolute residual
by at most 2.95e-20 T/s in the reference and 8.91e-19 T/s in the
response. The corresponding component-scaled changes are 1.72e-9 and
1.95e-8. This quadrature change cannot explain the large startup error.
Normal continuation refinement leaves the bulk magnetic rate at these
interior probes unchanged to about 4.3e-12 of its component scale, but
changes the near-boundary field sampled by the ribbon and its inherited
seed defect. The startup residual is not pointwise converged and must
not be made to look converged by normalization at each resolution.

The measured residual follows the predicted transported boundary defect.
At normal degree 1536 the largest component-scaled disagreement is
3.60e-6 for the reference and 1.52e-5 for the response. At degree 3072
the response disagreement rises to 2.99e-4: the higher-frequency
diagnostic itself requires further derivative/quadrature checks. These
are observed errors, not a proof that all integration and reconstruction
errors are below them. Relative radially scaled divergence is at most
2.4e-9 on these probes for the baseline. Neither a small divergence nor
agreement with the transported defect cancels the actual Faraday error.

Thus the volume test independently supports the ribbon transport
identity while exposing its limitation: it faithfully carries an
incompatible seed. The larger pointwise startup errors under a harder
harmonic cutoff are consistent with unresolved singular initial data,
but are not proof of a correct distributional limit. The next mathematical
test is the unchanged step's space-time weak Faraday balance and initial
trace, together with a third positive-time cap refinement. It is not a
new exterior fluid model, a fitted correction to E, or an automatic
declaration that every remaining failure is merely engineering.

Regression checks for this round: 170 distinct selected NumPy cases
(including symbolic identities and the new saved-history diagnostics)
and 54 JAX cases passed. Ruff formatting/checks and strict Sphinx also
passed. These counts concern the selected equation/diagnostic suites,
not the complete repository or numerical acceptance of this native case.
The detailed reports and large checkpoints still reference temporary
paths; the durable native replay archive required by G6 remains pending.

.. _gap-integrated-startup:

Continuous magnetic startup and time-integrated Faraday
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A discontinuous load does not require a discontinuous magnetic state.
For each unchanged saved generator A and first held forcing f, write
:math:`r_0=A x_0+f`. The affine exponential gives

.. math::

   \Delta x(t)=t\varphi_1(tA)r_0,\qquad
   \int_0^t x(s)\,ds=t x_0+t^2\varphi_2(tA)r_0.

The entire functions have series
:math:`\varphi_1(z)=\sum_{k\geq0}z^k/(k+1)!` and
:math:`\varphi_2(z)=\sum_{k\geq0}z^k/(k+2)!`. The diagnostic obtains
both actions from two auxiliary columns of one matrix exponential;
it does not invert A, even if A is singular. Compute r0 in the saved
coordinates before the energy-coordinate transform to avoid separately
transforming almost cancelling equilibrium terms. Small changes are
computed directly, not by subtracting nearly equal full states. The
exponential is exact in time for this finite held system up to numerical
evaluation error, not an exact solution of the spatial continuum model.

``check_mage_startup.py`` saves these changes and integrals alongside
the states and rates. The initial reference and response states are
unchanged. No new equilibrium, state projection, load ramp, mode filter
or fitted residual correction is used. A nonzero stationary state
contributes :math:`t x_0` to the integral, even when its change is zero.
Independent nilpotent and stationary examples test this explicitly.

The cap-48 and cap-96 native replays use offsets 0, 1e-8, 1e-7, 1e-6,
1e-5, 1e-4, 1e-3, 1e-2, 0.1 and 0.5 s. At twelve fixed off-interface
ionospheric probes covering both caps and conjugate closed footpoints,
the three-component magnetic change and two-component sheet-current
change are zero at t=0 and approach zero linearly. For cap 96, the
largest total-response component changes are:

.. list-table:: Continuous approach to the unchanged initial state
   :header-rows: 1

   * - Offset (s)
     - Magnetic change (T)
     - Sheet-current change (A/m)
   * - 1e-8
     - 1.164230e-16
     - 1.859996e-10
   * - 1e-7
     - 1.164224e-15
     - 1.859985e-9
   * - 1e-6
     - 1.164162e-14
     - 1.859879e-8

At 1e-8 s, the norm differences between change/t and the computed
initial right derivatives are 1.70e-6 for B and 1.04e-6 for K, relative
to those derivative norms. The reference remains stationary to the
saved equilibrium/replay precision: at 0.5 s its largest probe changes
are 1.41e-19 T and 4.14e-14 A/m. These are measured finite-space values,
not claims about singular pointwise traces. Both totals are continuous;
their difference, the induced correction, is therefore continuous too.

Continuity alone would hold for an incorrect finite ODE. The separate
``check_mage_footprints.py --startup-integrals`` audit therefore applies
the actual lower sheet law and independently reconstructed normal field
to test

.. math::

   \left\langle\psi,\Delta b_r\right\rangle
      +\left\langle\psi,\operatorname{curl}_S
          \int_0^t E_I(s)\,ds\right\rangle=0.

The sheet law is constant in time during this interval and wind is
zero, so its linear spatial map acts directly on the saved integral
of x. Use the same fixed-width C2 tests crossing both footprints,
including the singular current-field terms. No finite-difference time
derivative or quadrature over the fast initial layer is needed. The
result is in tesla, not tesla per second. An independent decaying
harmonic verifies this integral against its analytic solution, with
two loads sharing the initial magnetic state. Adding the same missing
magnetic change to both totals must fail their tests even though the
defect cancels from the correction.

For comparing native refinements, retain the per-test pilot rate scales
S from :ref:`gap-footprint-history-check` and use the dimensional
integrated budget :math:`0.001 t S`. Thus shrinking t cannot by itself
make a failed average Faraday rate pass. The initial zero change and
zero integral are checked exactly, not divided by a zero duration.
These cumulative windows are a finite set of space-time tests, not
every possible time test function.

At normal degree 6144 and projection order 8192, the cap-48 total
response has a worst scaled integrated residual of 2.24752% for the
two-degree tests (electric order 512). With cap degree 96 and electric
order 1024 it falls to 0.027854%; the worst five-degree value is
0.017550%. These are maxima
over all nine positive windows and individual test functions, not
ratios of aggregate norms. The same frozen pilot scales are used.

The first normal refinement, 1536/3072/6144, gives a two-degree
uncertainty estimate of 0.03096% of tS. That exceeds the separate
0.01% diagnostic allowance even though residual plus uncertainty is
below 0.1%. Extending this diagnostic to degree 12288 reduces its
last-two-increment estimate. The evolved magnetic state is unchanged.
For the reported degree-6144 residual, use the larger of the increments
3072 to 6144 and 6144 to 12288, including the finer result's difference
from the reported one. Independently compare electric orders
256/512/1024 and projection orders 2048/4096/8192 at degree 6144.
At degree 12288 also compare electric orders 512/1024 and projection
orders 8192/16384; add these extra changes conservatively to the
uncertainty of the finer-cutoff comparison. These are observed
refinement estimates, not rigorous bounds on every unresolved tail.

.. list-table:: Maximum (absolute integrated residual + u) / (t S)
   :header-rows: 1

   * - Latitude half-width
     - Total reference
     - Total response
     - Correction
   * - 2 degrees
     - 0.00005210%
     - 0.031334%
     - 0.031335%
   * - 5 degrees
     - 0.00001043%
     - 0.017679%
     - 0.009194%

The largest u/(tS) is 0.003525% at two degrees and 0.0001291% at
five degrees. Thus both budgets are met for **this integrated lower
Faraday subset**: fourteen spatial tests per width, both totals and
their difference, with the initial state retained and windows extending
down to 1e-8 s. No claim of physical nanosecond dynamics is made.
In particular, a smaller duration alone was not used to hide the
coarse cap space's failed average Faraday rate.

Reproduce the current replay and lower-boundary audit:

.. code-block:: bash

   python scripts/tools/check_mage_startup.py \
       /private/tmp/native-joint-C96-B6144-D384-assembly.npz \
       --output native-startup.json \
       --offsets 0 1e-8 1e-7 1e-6 1e-5 1e-4 1e-3 1e-2 0.1 0.5

   python scripts/tools/check_mage_footprints.py \
       /private/tmp/native-joint-C96-B6144-D384-assembly.npz \
       --startup-integrals native-startup.npz \
       --normal-degrees 3072 6144 12288 --normal-order 8192 \
       --quadrature-orders 256 512 1024 --half-widths 2 5 \
       --output native-startup-faraday.json

For the independent projection comparisons, repeat the latter command
with degree 6144 and normal orders 2048 and 4096, then with degree
12288 and normal order 16384; use electric order 512 in each case.
The recorded direct-derivative replays are
``/private/tmp/native-C48-D384-startup-integrated-direct.{json,npz}``
and ``/private/tmp/native-C96-D384-startup-integrated-direct.{json,npz}``.
Reports ``native-C96-startup-weak-direct-q{2048,4096,8192}.json`` and
``native-C96-startup-weak-normal12288{,-q16384}.json`` in the same
directory retain all signed terms and sampling/assembly metadata.
The large checkpoints and source tables still need the durable G6
archive; these temporary paths do not meet that release requirement.

This confirms continuous magnetic/current startup for the finite
model and extends the independently tested lower Faraday balance
through the unchanged switch. It is **not** a complete space-time
volume or upper-boundary audit, a third cap-space convergence study,
or a theorem for the singular infinite-dimensional initial layer.
The initial finite spatial E jump remains distinct from the allowed
temporal E step. The ordinary curved workflow remains guarded.
Selected regression suites pass 263 NumPy and 182 JAX cases; these
counts do not represent the complete repository test suite.

.. _gap-integrated-volume:

Integrated volume and endpoint checks: candidate not accepted
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The same saved cap-96 startup integrals now supply the actual sheet
electric integral and complete magnetic change to the ribbon audit:

.. math::

   \mathcal E(t)=\int_0^t E(s)\,ds,\qquad
   \Delta b+\nabla\times\mathcal E=0.

This uses the unchanged affine exponential, not a finite-difference time
derivative. The four interior probes remain at colatitudes
25, 75, 100 and 155 degrees, longitudes 17, 73, 153 and 291 degrees,
and radii 7.2, 7.8, 8.6 and 7.6 Mm. Both totals and the initial zero
window are retained. The diagnostic differentiates the reconstructed
electric integral independently in all three spatial directions.

Let S be the larger absolute value of the magnetic-rate and electric-curl
components over the earlier cap-96 saved history, separately for each
probe, component and total state. This is a **fixed exploratory scale**,
not a completed preregistration of every G3 measurement. In percent of
tS, the largest response residual at the fixed probes is:

.. list-table:: Normal-continuation sensitivity, unchanged state
   :header-rows: 1

   * - End of integration window (s)
     - Degree 1536
     - Degree 3072
     - Degree 6144
   * - 1e-8
     - 129.902
     - 263.964
     - 217.987
   * - 0.01
     - 91.4261
     - 103.086
     - 54.4206
   * - 0.5
     - 4.97507
     - 3.42389
     - 1.32899

The reference maximum is approximately 0.077889% at all three cutoffs.
The initial change, electric integral and residual are exactly zero.
Positive durations cannot make a failed mean rate pass: they also
multiply the scale. These cutoff comparisons are plainly not converged.
At the hardest cutoff, disagreement with the transported-seed identity
also reaches 0.283% of tS at the unchanged derivative and ribbon rules;
those diagnostics need their own refinement before any precision claim.
The large reported Faraday discrepancies are not acceptance results
with a completed numerical uncertainty budget.

A separate calculation removes the inner potential's harmonic cutoff.
``regional_newton_trace`` evaluates the physical-space Newton single
layer of the distributional surface Laplacian of the regional potential,
including both footprint line sources. Only the exponentially decaying
finite-gap images and upper contribution remain harmonic. This
independent normal change is **not substituted into the ribbon electric
field** or fitted to the sheet curl. The question is whether the actual
finite-state normal change satisfies the required seed identity.

At the northern seed of the third volume probe, colatitude
58.8889934 degrees and longitude 153 degrees, the response gives:

.. list-table:: Independent seed balance divided by the positive duration
   :header-rows: 1

   * - Window (s)
     - Direct normal change / t (T/s)
     - Surface curl of electric integral / t (T/s)
     - Sum (T/s)
   * - 1e-8
     - 1.5635498e-10
     - -1.5702554e-11
     - 1.4065242e-10
   * - 0.001
     - 3.0659007e-11
     - -1.5052179e-11
     - 1.5606828e-11
   * - 0.01
     - 1.5658151e-11
     - -1.5455865e-11
     - 2.0228565e-13
   * - 0.5
     - 1.0651654e-11
     - -1.0652392e-11
     - -7.3885174e-16

This seed is off the footprint, not an evaluation on the singular line.
Tightening adaptive relative tolerance from 1e-6 to 1e-8, with derivative
step fixed at 1e-4, changes the mean normal trace by at most 6.97e-17 T/s
across the four probes, positive windows and both totals. Independently
halving the derivative step changes the mean curl by at most 1.72e-17 T/s.
The largest reported adaptive regional norm estimate is 2.14e-14 T/s;
it is neither a rigorous bound nor an individual sample's error bar.
These comparisons establish a resolved early-time discrepancy in this
check, not a full acceptance uncertainty budget. In particular, removing
the normal harmonic cutoff does not remove the initial finite-space
defect. Other approximations, including the finite state and current
field, have not been removed by this Newton evaluation.

Endpoint matching is checked separately on six cap ribbons and three
conjugate ribbons. At the upper sphere the integral includes the full
held drive, :math:`t(E_{M,t}-Zg_M)`, and ideality applies to the entire
driven field. At a conjugate endpoint the required field is the actual
second sheet law. Using the degree-1536 continuation, the largest mean
electric mismatch is 1.993e-7 V/m on caps and 2.286e-7 V/m on closed
lines for the response; the reference maxima are 7.071e-11 and
9.097e-13 V/m. The upper normal-Faraday mean residual is at most
4.855e-14 T/s in either total. These encouraging finite probes do not
certify the endpoints without independent diagnostic refinement, and
cannot cancel the failed lower/volume check.

Reproduce the added audits with the checkpoint and replay above:

.. code-block:: bash

   python scripts/tools/check_mage_gap_history.py CHECKPOINT.npz \
       --startup-integrals native-startup.npz --volume \
       --normal-degree 1536 --output volume1536.json
   # Repeat at normal degrees 3072 and 6144, with new output names.

   python scripts/tools/check_mage_gap_history.py CHECKPOINT.npz \
       --startup-integrals native-startup.npz --endpoints \
       --output endpoints1536.json

   python scripts/tools/check_mage_gap_history.py CHECKPOINT.npz \
       --startup-integrals native-startup.npz --seed-normal-tolerance 1e-8 \
       --derivative-step 5e-5 --output seed-normal.json
   # Compare tolerance 1e-6 and 1e-8 at step 1e-4, then halve the step.

The detailed reports are
``/private/tmp/native-C96-startup-volume{1536,3072,6144}.json``,
``/private/tmp/native-C96-startup-endpoints1536.json``, and
``/private/tmp/native-C96-startup-newton{6,8-h4,8}.json``.
The frozen volume scale comes from
``/private/tmp/native-C96-D384-gap-history.json``. These temporary
artifacts still do not constitute the durable native archive required
by G6.

The conclusion is narrower than either "the model is finished" or
"inductive mapping is impossible". The current finite candidate does
not pass the required full Faraday checks. Continuous magnetic startup
and successful finite-width lower tests remain valid results. A further
state-space re-solve and a trace-consistent volume reconstruction must
demonstrate the missing convergence; no initial sample is discarded,
no load is ramped, and no residual is subtracted to claim success.
The ordinary curved workflow remains disabled.

.. _gap-startup-state-refinement:

Independent cap and closed-space startup refinements
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The next experiment changes the **evolved potential spaces**, rather than
only their harmonic evaluation. D denotes the closed-region polynomial
degree and C the degree in each cap. Keep the degree-24, order-3 current
space, both real longitude phases, the native three-knot input fit, the
upper potential and impedance, and the lower/upper current-field tables
at degrees 6144/3072. Independently assemble magnetic energy at order
3072 and lower boundary work at order 3200. Re-solve the reference
equilibrium and both total histories at each resolution. Each response
starts from that reference state, with the same abrupt load change.

The ten startup offsets remain 0, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4,
0.001, 0.01, 0.1 and 0.5 seconds. The exact affine exponential supplies
states, rates, magnetic changes and electric time integrals. The
independent Newton trace has relative quadrature tolerance 1e-8; the
surface-curl derivative step is 5e-5 radians. No field is adjusted to
fit Faraday, no load is ramped, and no initial sample is removed.

At the previously difficult third seed, theta=58.8889934 degrees and
phi=153 degrees, the matched C=48 comparison gives the following
**signed instantaneous** total-response Faraday residuals, in T/s:

.. list-table:: Closed-space refinement at the same off-interface seed
   :header-rows: 1

   * - D
     - Initial right rate
     - At 0.001 s
     - At 0.01 s
     - At 0.1 s
   * - 192
     - 1.90674e-11
     - -3.02770e-12
     - 3.07553e-13
     - -7.04009e-15
   * - 384
     - 1.29663e-10
     - -1.02616e-11
     - -7.10051e-14
     - -3.35116e-15
   * - 512
     - -5.73331e-11
     - 2.59092e-12
     - 1.71146e-14
     - -3.15117e-15
   * - 768
     - 8.21627e-11
     - -5.95330e-13
     - -9.76302e-15
     - -3.21761e-15

The absolute instantaneous defect at 0.01 s falls by about 31 times
from D=192 to 768. The initial rate is plainly nonconverged and
nonmonotone. Integrated residual divided by elapsed time is a different
quantity: at 0.01 s it is -1.09511e-12, 2.02289e-13, 2.16889e-14 and
6.53562e-14 T/s, respectively. Its last refinement is worse, despite the
improved instantaneous rate. Both checks must be retained. At 0.5 s
those means are -2.48400e-14, -7.38789e-16, -2.34820e-15 and
-1.93042e-15 T/s. The largest reference residual across all four seeds
and offsets stays below 5.8e-15 T/s in these comparisons.

For D=768, tightening the independent Newton relative tolerance from
1e-8 to 1e-9 changes the instantaneous normal rate by at most
1.83e-18 T/s across all four seeds, ten offsets and both totals.
Then halving the derivative step from 5e-5 to 2.5e-5 changes the curl
by at most 3.99e-18 T/s. These are separate diagnostic refinements;
neither changes the evolved state. They resolve the much larger
initial discrepancy, but are not a full two-increment uncertainty
budget for every G3 observable.

Independently hold D=384 and increase C=48, 96, 192. The maximum
absolute instantaneous response residual across the two cap seeds is:

.. list-table:: Cap refinement, T/s
   :header-rows: 1

   * - C
     - At 0.001 s
     - At 0.01 s
   * - 48
     - 1.84479e-12
     - 1.32947e-13
   * - 96
     - 3.26631e-14
     - 1.37360e-15
   * - 192
     - 1.54158e-15
     - 1.61180e-15

The C=192 cap mean residuals are also below 1.7e-15 T/s for the tested
windows ending at or after 0.001 s. Refining caps leaves the larger
closed-region defect almost unchanged. This spatially selective response
to independent refinements supports a representation error; it is not
evidence that a missing physical term has been supplied.

Bulk magnetic states are much less sensitive. Embed each coarse state
exactly into the finer coordinates, measure its difference with the finer
physical magnetic metric, and use the single fixed scale
sqrt(2 U_ref,initial)=1.0577431e6 sqrt(J) from C=96, D=384. The maximum
response difference across these ten offsets, in percent of that scale,
is 2.66270e-5 for D=192 to 384, 5.04136e-6 for 384 to 512 and 3.78067e-6
for 512 to 768, all at C=48. At D=384, cap increments 48 to 96 and 96
to 192 give 1.41217e-6 and 4.44143e-8 percent. These norms include the
re-solved initial equilibrium. They do not certify local derivatives,
and reuse the assembly's energy form rather than an independent G4
energy audit.

Interface checks remain important. The initial response E_phi jump is
about 4.48e-4 V/m at every space. At D=384 and 0.01 s, the maximum jump
over both footprints and longitudes is 3.43178e-6, 1.92938e-8 and
2.39618e-8 V/m for C=48, 96 and 192. Increasing C from 96 to 192 does
not improve every jump. A converged bulk state and accurate cap probes
therefore do not complete interface acceptance.

The positive-time improvement is consistent with the conditional
analytic-semigroup argument in :ref:`gap-weak-wellposedness`; it is not
a proof of that argument's full reconstruction hypotheses. In particular
it does not turn the earlier failed, cutoff-sensitive volume evaluation
into a pass. Its normal continuation and the complete weak initial layer
remain separate checks.

The numerical refinement driver is now versioned as
``scripts/tools/check_mage_resolution.py``. It checks nested spaces and
supports separately refining either region. Reused assemblies must match
SHA256 fingerprints of the parent and both current-boundary tables, as
well as the space and quadrature settings. The numerical experiments
above used its temporary predecessor with the same physical assembly;
their historical files do not retroactively acquire those fingerprints.
The new driver is independently regression-tested on a small physical
axisymmetric case, including a changed-table negative control.

For example, a joint refinement and its two distinct seed checks use:

.. code-block:: bash

   python scripts/tools/check_mage_resolution.py PARENT.npz \
       --degrees 768 --cap-degree 192 \
       --energy-order 3072 --work-order 3200 --prefix joint-refinement
   python scripts/tools/check_mage_startup.py \
       joint-refinement-D768-assembly.npz --output startup.json \
       --offsets 0 1e-8 1e-7 1e-6 1e-5 1e-4 0.001 0.01 0.1 0.5
   python scripts/tools/check_mage_gap_history.py \
       joint-refinement-D768-assembly.npz --startup-rates startup.npz \
       --seed-normal-tolerance 1e-8 --derivative-step 5e-5 \
       --output startup-rate.json
   python scripts/tools/check_mage_gap_history.py \
       joint-refinement-D768-assembly.npz --startup-integrals startup.npz \
       --seed-normal-tolerance 1e-8 --derivative-step 5e-5 \
       --output startup-integral.json

The independent-refinement reports are
``/private/tmp/native-C48-D{192,384,512,768}-startup{,-rate}-newton8.json``
and ``/private/tmp/native-C192-D384-startup{,-rate}-newton8.json``;
their matching ``startup-integrated-direct.npz`` files retain the exact
states, rates, changes and integrals. Temporary source tables and
checkpoints still need the durable archive required by G6.

The combined C=192, D=768 re-solve uses the versioned driver, with
C=192, D=384 as parent, and preserves hashes of that parent and the two
boundary tables. Its common-space magnetic metric is identical to the
parent's at the same quadrature; this is an embedding/assembly check,
not a quadrature-convergence result. The saved checkpoint is
``/private/tmp/native-joint-C192-D768-B6144-D768-assembly.npz``.

Across the original five saved native times (three knots and their
midpoints), its twelve archived inner-sphere continuity probes agree
closely with C=48, D=384. The maximum vector difference in K is
4.22e-11 A/m for the total reference and 3.12e-11 A/m for the total
response. For the full three-component sheet E the corresponding
differences are 7.16e-12 and 7.47e-12 V/m. These evaluations use the
exact regional potential gradient and the unchanged current-field
table, not a truncated gradient of the normal-field continuation.
The fixed coarse-history maximum vector scales are 0.118056/0.117608
A/m and 0.0201137/0.0283263 V/m, respectively. Smaller differences
also result when comparing either separately refined parent with the
combined solve. This supports the stability of these sampled physical
fields. It neither tests their spatial derivatives nor includes the
sub-millisecond startup; those remain independent measurements.

The combined space also preserves the startup magnetic history. Its
maximum energy-norm response difference from C=48, D=384 over the ten
startup offsets is 5.81725e-6 percent of the same fixed initial reference
scale. Differences from C=192, D=384 and C=48, D=768 are 5.76823e-6 and
1.39939e-6 percent, respectively. The two totals have exactly equal
initial coordinate arrays and exactly zero initial magnetic change.

Refining both regions together materially improves the early interface
check. These are maximum absolute E_phi jumps across both hemispheres
and all reported longitudes, in V/m, for the total response:

.. list-table:: Separate versus combined refinement
   :header-rows: 1

   * - C / D
     - At 0.001 s
     - At 0.01 s
     - At 0.1 s
     - At 0.5 s
   * - 48 / 384
     - 3.10685e-5
     - 3.43178e-6
     - 5.48834e-8
     - 3.88401e-9
   * - 48 / 768
     - 3.86192e-5
     - 3.45365e-6
     - 5.44278e-8
     - 9.27705e-10
   * - 192 / 384
     - 8.15537e-6
     - 2.39618e-8
     - 6.83499e-9
     - 7.18599e-9
   * - 192 / 768
     - 7.51051e-7
     - 2.70878e-9
     - 3.09002e-9
     - 3.58724e-9

At 0.01 s the combined jump is about 1267 times smaller than the
coarse-space jump. Neither separate refinement achieves that reduction.
Later jumps still need not improve monotonically, and the initial jump
remains about 4.48e-4 V/m. This supports a resolved positive-time layer
under joint refinement, not continuity of the incompatible initial
electric trace. The unchanged replay is
``/private/tmp/native-C192-D768-startup-integrated-direct.{json,npz}``.

The independent combined-space startup audit retains both instantaneous
and integrated balance. At the third seed its signed total-response
residuals are:

.. list-table:: Combined-space seed balance, T/s
   :header-rows: 1

   * - Offset (s)
     - Instantaneous residual
     - Integrated residual / offset
   * - 0
     - 1.09921e-10
     - Not divided; zero integrated residual
   * - 1e-8
     - 1.09876e-10
     - 1.09898e-10
   * - 0.001
     - -6.53836e-13
     - 8.26844e-13
   * - 0.01
     - -9.52531e-15
     - 6.54002e-14
   * - 0.1
     - -3.21831e-15
     - 3.22075e-15
   * - 0.5
     - -3.22184e-15
     - -1.93105e-15

The largest cap residuals for windows ending at or after 0.001 s are
below 1.6e-15 T/s in both versions of the check. The reference maximum
over every seed and startup offset is 4.02e-15 T/s. The reported Newton
regional norm estimates reach 1.52e-14 T/s for rates and 1.33e-14 T/s
for mean changes; these batched adaptive estimates are not individual
probe error bars. Use the separate quadrature and derivative comparisons
above rather than claiming accuracy from the tolerance alone.

The 0.01-second instantaneous response balance is about 0.062% of its
larger physical side, but its mean balance over that entire window is
about 0.42%. These explanatory ratios do not replace the frozen budgets.
In particular, an accurate endpoint rate does not retrospectively pass
the integrated startup. Reports
``/private/tmp/native-C192-D768-startup-rate-newton9.json`` and
``/private/tmp/native-C192-D768-startup-newton9.json`` retain every
signed term, including the zero window, using tolerance 1e-9 and step
2.5e-5. Joint refinement strengthens the evidence for a spatial initial
layer but does **not** complete the weak-startup or full-volume gates.

The combined history also has an independent Newton seed check at all
five times, including **both** rate limits at the interior input knot.
With relative tolerance 1e-9 and derivative step 2.5e-5, the largest
absolute reference seed residual is 4.06e-15 T/s. The response maximum
over the samples after startup is 3.35e-15 T/s; its initial right rate
still reaches 1.10e-10 T/s. The maximum response footprint E_phi jump
after startup is 2.20e-9 V/m, versus 4.48e-4 V/m initially. The first
positive saved time is about 4.78 s, so this result does not resolve
the intervening layer. Signed terms and the rate-side metadata are in
``/private/tmp/native-C192-D768-history-newton9.json``. These are finite
probe results, not a substitute for the unresolved complete volume and
interface acceptance or its independent diagnostic uncertainty budget.

Small dimensional numbers must not be mistaken for uniform relative
accuracy. At the second reference seed, the largest physical-side
magnitude in this combined history is only 1.72245e-13 T/s, while the
residual reaches 2.30060e-15 T/s: about **1.34%**. At the third reference
seed the corresponding retrospective ratio is 0.175%. These explanatory
scales are not new frozen acceptance scales and do not replace the G3
contract. They demonstrate why the reference total must remain in the
audit even when the larger response looks accurate. More cap/closed
refinement alone has barely changed this residual floor; the other
magnetic representations and assemblies still need separate checks.

A further cross-check revisits the two previously re-solved D=512,
C=48 histories with lower current-field degrees 6144 and 12288. It uses
the same untruncated Newton normal trace, tolerance 1e-9 and derivative
step 2.5e-5 at the initial and final saved times. **Superseded diagnostic:**
these evaluations used source order 128 rather than the assembly's 600.
The apparent deterioration in this historical table must not be used as
evidence against field refinement; see the corrected check below.

.. list-table:: Final reference seed residuals, T/s
   :header-rows: 1

   * - Lower current-field degree
     - Northern cap
     - Second seed
     - Third seed
     - Southern cap
   * - 6144
     - 6.72032e-16
     - -2.29456e-15
     - -3.99466e-15
     - -1.02517e-15
   * - 12288
     - 3.50716e-15
     - -2.76767e-15
     - -2.38982e-14
     - 4.29608e-15

The corresponding reference magnetic rates change negligibly; most of
this difference is in the electric curl. The final response residual at
the third seed similarly changes from -3.32497e-15 to -1.98345e-14 T/s.
This does not invalidate the previously measured improvement of the
finite-band and finite-width weak tests under field refinement. It does
invalidate any inference of uniform pointwise convergence from them.
The reports are
``/private/tmp/native-B{6144,12288}-D512-end-history-newton9.json``.
Halving the derivative step again to 1.25e-5 at degree 12288 changes
the curl by at most 6.67e-18 T/s, far below the observed difference.
The finer report has suffix ``-h125.json``. Thus underresolution of
this finite-difference stencil is not an explanation for the worsened
pointwise result. No new physical term is inferred from that result,
but no pointwise-convergence claim is made either.

.. _gap-shared-reconstruction-audit:

Shared volume, trace and energy reconstruction audit
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The next check fixes the solved histories and distinguishes three issues:
Green-integration accuracy, the volume field's boundary traces, and the
magnetic metric. It changes no physical equation, current coordinate,
initial state, incoming drive, load or evolution operator.

**Correction to the diagnostic.** The saved assemblies use current/source
quadrature order 600. The history audit previously defaulted to 128 when
rebuilding the paired and terminating-sheet fields. Increasing their
harmonic cutoff without refining this integral can worsen the diagnostic
even when the solved field improves. The audit now inherits the saved
order; an explicit ``--source-order`` remains available for independent
refinement, and the report records whether the value was inherited.
There is no automatic degree-dependent accuracy claim.

For the same two D=512, C=48 re-solves, matching source order 600 gives:

.. list-table:: Corrected final reference seed residuals, T/s
   :header-rows: 1

   * - Lower current-field degree
     - Northern cap
     - Second seed
     - Third seed
     - Southern cap
   * - 6144
     - 5.59818e-16
     - -1.02381e-15
     - -3.24782e-15
     - -7.80220e-16
   * - 12288
     - -1.15521e-16
     - 5.27411e-16
     - 6.32883e-16
     - -5.44089e-17

Every reference probe improves in absolute error. The maximum decreases
by a factor of 5.13; at degree 12288 it is about 38 times smaller than
the earlier underintegrated evaluation. The corresponding final response
maximum is 5.03e-16 T/s. Doubling source quadrature to 1200 changes these
four final reference/response residuals by less than 3.5e-19 T/s in both
field spaces. These are independent fixed-state evaluations, not new
equilibrium solves or evidence that the whole model passes. The second
reference residual is still about 0.31% of its small local normal rate.

An independent high-degree manufactured Green test makes this failure
mode explicit. For S=(r-a)(R-r), B_r=l(l+1)S/r² and B_cf=S'/r, prescribe
the exact source j_df=(S''-l(l+1)S/r²)/(mu0*r). At the native radii and
l=6144, order 128 gives about 0.133% error in the lower tangential field,
while order 256 agrees within 1e-9 relative error. The exact solution is
known before the quadrature, and both boundaries are checked. No native
residual is used to choose or correct the source.

**Volume versus boundary traces.** ``--boundary-traces`` now compares the
same magnetic rate (or integrated change) from both reconstructions. At
the lower sphere it subtracts the regular-below field and compares the
magnetic jump that defines K. At the upper sphere it compares the
tangential field that defines g. Potential and current differences are
reported separately; none is subtracted from the physical solution.
The four fixed probes are colatitudes (23,61,119,157) degrees and
longitudes (17,73,153,291) degrees. They are off interfaces, so this is
not a singular-trace or global bound.

For the degree-12288, D=512 history, the final lower potential-trace
maximum differences under normal-continuation refinement are:

.. list-table:: Potential part of volume-minus-boundary trace, T/s
   :header-rows: 1

   * - Continuation degree
     - Reference
     - Response
   * - 1536
     - 4.12807e-15
     - 9.47512e-15
   * - 3072
     - 1.45532e-15
     - 2.12675e-15
   * - 6144
     - 9.41862e-16
     - 1.35016e-15

The current-trace differences are independent of this potential
refinement: at the lower sphere their maxima are 2.23e-17 / 4.61e-17
T/s; at the upper sphere 1.97e-17 / 2.30e-17 T/s. The upper potential
difference is below 4e-23 T/s at degree 6144. This isolates a substantial
finite potential-continuation error instead of interpreting it as an
extra boundary condition. It does not bound the volume curl defect.

**Magnetic energy.** The current and potential blocks have an exact
orthogonality reason, not a neglected coupling:

.. math::

   \int_\Omega (-\nabla V)\cdot\mathbf b_c\,dV
   =-\int_{\partial\Omega}V\,\mathbf b_c\cdot n\,dS
     +\int_\Omega V\,\nabla\cdot\mathbf b_c\,dV=0.

The current reconstruction is solenoidal, has zero normal traces on both
spheres and is zero below the sheet. The potential part includes both
the gap and lower field. This argument includes separating currents when
normal continuity is interpreted distributionally; it does not require
the currents' curl to vanish. Current/current cross terms, including both
paired and terminating sheets, must still be retained. The independent
full-vector energy test now checks all of them, plus potential/current
orthogonality. It uses a manufactured radial flux, independent physical
field integration and both real Fourier phases, on NumPy and JAX.

The audit also compares the saved potential metric with the energy of
its finite solid-harmonic continuation, for the same coefficients. It
retains the signed difference, rather than clipping a negative quadrature
error or claiming that a tiny energy tail controls pointwise derivatives.
Here those coefficients are magnetic **rates**, so the quadratic values
have units J/s², not the physical magnetic energy in J. At the final
sample their physical-metric values are 8637.55 / 678838.53 J/s² for
reference/response. The relative quadratic differences decrease from
3.22e-8 / 9.20e-10 at degree 1536, through 7.66e-9 / 2.12e-10 at 3072,
to 1.78e-9 / 3.70e-11 at 6144. Those small numbers coexist with the
larger trace differences above.

The initial response rate is much harder: its metric value is
1.56015e9 J/s², and the missing fractions at these three degrees are
0.760%, 0.666% and 0.582%. Its lower potential-trace maximum difference
actually increases from 1.35e-10 to 1.54e-10 to 1.73e-10 T/s, compared
with a boundary-law trace magnitude 4.38e-9 T/s. These are retained
failures of uniform pointwise convergence, now isolated to the potential
continuation rather than confused with source quadrature. The reference
initial rate should be zero; its metric is only 3.35e-16 J/s², so a
relative tail fraction of that numerical equilibrium residue is not a
meaningful physical acceptance measure. No initial sample is dropped.

The separate native current-energy tail still needs refinement; a small
boundary value difference alone cannot certify it.

**Startup remains an actual limitation.** Repeating the combined C=192,
D=768 replay with inherited source order 600 leaves the initial response
defect at the third seed at 1.09921e-10 T/s. At 0.01 s its instantaneous
residual is -8.93221e-15 T/s, while the mean integrated residual over that
window is 6.59933e-14 T/s (about 0.058% and 0.423% of their respective
physical sides). Thus fixing the audit does not remove the finite-state
initial layer or complete G3. Both startup reports retain every offset,
the initial right rate and the exactly zero integrated window.

Reproduce these checks with the versioned ``check_mage_gap_history.py``
driver, the named saved assemblies above, and ``--time-indices 0 4``.
Use ``--seed-normal-tolerance 1e-9 --derivative-step 2.5e-5`` for the
corrected seed check, or ``--boundary-traces --normal-degree L`` for
the separate continuation/energy check. Native reports are
``/private/tmp/native-D512-source{600,1200}-seed.json``,
``/private/tmp/native-B12288-D512-source{600,1200}-seed.json``,
``/private/tmp/native-D512-volume-boundary-energy{1536,3072,6144}.json``
and ``/private/tmp/native-C192-D768-startup-{rate,integrated}-source600.json``.
These local evidence files are not yet a durable native-data archive.

.. _gap-startup-energy-quadrature:

Independent potential-energy quadrature on startup fields
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The next check holds the C=192, D=768, lower-field-degree-6144 solution
fixed and independently integrates its actual startup potential fields.
It compares the saved energy metric with the Newton double integral,
not with another finite solid-harmonic continuation. For selected
coefficient columns X, the diagnostic contracts gradients before the
kernel products and computes the small Gram :math:`X^*H X`. Both real
longitude phases and signed field cross terms are retained. This is
the same physical integral as the full coordinate metric, without
allocating another large metric or changing the dynamical state.

The fields are both total magnetic states, the instantaneous response
rate, and, for positive windows, the mean response change
:math:`[b(t)-b(0)]/t`, at 0, 0.001, 0.01 and 0.1 seconds. Only the
inner potential contribution is tested here. Its finite-gap smooth
image is subtracted consistently from the saved metric to compare
free-space inner-sheet energies. Each field is normalized by its saved
magnetic norm; dimensional scales and all Gram entries are preserved
in the report. Roundoff-sized equilibrium reference rates are recorded
dimensionally, not magnified into order-one test fields.

.. list-table:: Maximum absolute change of the normalized selected-field Gram
   :header-rows: 1

   * - Independent quadrature order
     - Difference from saved order 3072
   * - 2048
     - 1.85502e-5
   * - 3072
     - 2.77112e-13
   * - 4096
     - 4.50061e-6

The largest coarse/fine changes are in the initial response-rate
squared norm. Agreement at the same order also checks the contracted
calculation against the original full metric. Independent tests compare
with a known solid-harmonic energy, and exercise general real and complex
field combinations on NumPy and JAX.

These small changes narrow the numerical investigation; they are not
an operator-norm bound over all coordinates, a spatial-derivative error
bound or completion of the native energy/work gate. In particular, they
do not waive the startup Faraday defects or the separate current-field
tail. Reproduce with ``check_mage_energy.py``, the C=192, D=768 assembly
and startup replay above, ``--orders 2048 3072 4096``. The report is
``/private/tmp/native-C192-D768-startup-energy-quadrature.json``.

.. _gap-finer-startup-replay:

Finer joint startup re-solve and independent equation check
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The next solve increases the closed potential degree from 768 to 1024
and the lower boundary's current-field degree from 6144 to 12288,
holding cap degree 192 fixed. It has 13124 magnetic coordinates. The
current-coordinate space, upper space and load, volume-current field,
native forcing, initial reference-equilibrium prescription and physical
equations are unchanged. Both loads are re-solved, including the refined
reference equilibrium used to initialize both histories. This is a
**joint** refinement, not an isolated estimate of either change.

The five saved times and every incoming coefficient are bit-for-bit
unchanged. Embedding the old regional coordinates exactly into the new
space, the maximum changes in reference, response and correction are
7.35e-10, 8.28e-10 and 3.00e-9 in the new magnetic-energy norm, each
divided by its own peak history norm. Those peak square-root quadratic
norms are 1.05774e6, 1.05774e6 and 9.59243e4 J^(1/2).
This supports stable bulk histories, not equally accurate derivatives.

The unchanged held interval is replayed with the augmented exponential
at 0, 0.001, 0.01, 0.1 and 0.5 seconds. No load ramp, initial-state
projection, eigenmode removal or residual correction is introduced.
The first sample retains its right derivative and the exactly zero
time integral. The independent Newton normal trace has no normal-field
harmonic cutoff. All four seed coordinates are retained, with both
total solutions checked separately.

At the difficult third seed, the response gives the following signed
residuals. The integrated columns divide the magnetic-change plus
electric-integral curl by the positive window length, so all entries
have units T/s; they are not instantaneous rates.

.. list-table:: Fixed third seed, before and after joint refinement
   :header-rows: 1

   * - Time/window (s)
     - Old instantaneous
     - New instantaneous
     - Old mean integrated
     - New mean integrated
   * - 0.001
     - -6.53242e-13
     - 1.02133e-13
     - 8.27437e-13
     - 4.90045e-13
   * - 0.01
     - -8.93221e-15
     - -3.74127e-15
     - 6.59933e-14
     - 2.72185e-14
   * - 0.1
     - -2.62492e-15
     - 5.14065e-16
     - 3.81393e-15
     - 2.91958e-15
   * - 0.5
     - -2.62714e-15
     - 5.16676e-16
     - -1.33724e-15
     - 9.96557e-16

At 0.01 s the instantaneous error decreases from about 0.0577% to
0.0242% of the local physical terms, but the mean integrated error
only decreases from 0.423% to 0.175%. At 0.001 s the latter is still
3.05%. These local ratios explain the defect; they do not replace the
frozen dimensional scales or complete measurement set in the acceptance
contract. The initial third-seed right-rate defect grows from
1.09921e-10 to 1.75728e-10 T/s. Other small residuals are also
nonmonotone: the second seed's mean error at 0.1 s increases. None is
discarded. A narrowing weak initial layer is a possible interpretation,
not a demonstrated reconstruction theorem or a passing finite candidate.

The final-time reference residuals at the four seeds are
(-9.87e-17, 4.77e-16, 6.52e-16, -2.72e-17) T/s; the response maximum
is 5.39e-16 T/s. The second reference residual is still about 0.276%
of its small local normal rate. Thus neither subtracting the two totals
nor reporting only the later response would be an adequate validation.

The potential-energy check is repeated on the new startup fields.
Orders 3072 and 4096 change the normalized selected-field Gram by at
most 1.033e-5, again largest for the initial response-rate norm.
This remains a selected-field quadrature check, not an all-direction
bound for the larger state space.

The closed-region Newton source now uses
:math:`P'_{k+1}=(k+2)P_k^{(1,1)}/2` and one all-degree Legendre
recurrence. It evaluates the same polynomials and derivatives in linear,
rather than quadratic, degree cost. The same native history audit takes
about 45 seconds instead of 463 on this host; differences in the normal
trace are at most 1.11e-17 T/s over its initial/final samples. An
independent Jacobi-source test checks the whole integral, not just the
recurrence's return shape. The integration rule, footprint line sources
and model are unchanged.

For the startup integrals, halving the electric differentiation step
from 2.5e-5 to 1.25e-5 radians changes the mean curl by at most
1.38e-18 T/s. Doubling the current-source quadrature from 600 to 1200
at the smaller step changes it by at most 9.74e-19 T/s. Tightening the
Newton relative tolerance from 1e-9 to 1e-10 changes the mean normal
trace by at most 4.30e-17 T/s. A second tightening to 1e-11, with the
source order and derivative step fixed, changes it by at most
5.29e-21 T/s. These are much smaller than the measured
early-time defect. They do not supply a complete release uncertainty
budget or an infinite-tail bound.

The new checkpoint is
``/private/tmp/native-joint-C192-D1024-B12288-D1024-assembly.npz``.
Reproduce with ``check_mage_resolution.py`` using the C=192, D=768
parent, ``--degrees 1024 --cap-degree 192 --energy-order 3072
--work-order 3200`` and the named degree-12288 inner table. Replay
with ``check_mage_startup.py --offsets 0 .001 .01 .1 .5``. The
``check_mage_gap_history.py`` startup reports have prefix
``/private/tmp/native-C192-D1024-B12288-startup-`` and suffixes
``{rate,integrated}-source600.json`` and
``{rate,integrated}-source1200-h125.json``. The latter use source order
1200, Newton tolerance 1e-10 and differentiation step 1.25e-5.
The integrated report with suffix ``-tight.json`` repeats that check
at Newton tolerance 1e-11.
All signed physical terms and coordinates are in those reports. These
local checkpoints are still not the durable archive required by G6.
The curved workflow guard remains in place.

.. _gap-startup-latitude-bands:

Resolved startup tests beyond the footprints
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The next diagnostic extends the unchanged C=192, D=1024 startup to
two-degree-half-width C2 latitude bands centred at colatitudes
24, 58, 62, 90, 118, 122 and 156 degrees, besides both physical
footprints at approximately 55.5138 and 124.4862 degrees. Each retains
the seven real longitude phases through m=3, giving 63 tests. Overlap
between bands is intentional; these are independent test functions,
not a partition or a smoothing of the solution. The 58-degree band
includes the previously difficult northern closed-region seed.

For each fixed test function w, the diagnostic evaluates

.. math::

   R_w(t) = \left\langle w,\Delta b_r(t)\right\rangle
   - \frac{1}{a}\left\langle
       \partial_\theta w,\int_0^t E_\phi\,ds\right\rangle
   + \frac{1}{a}\left\langle
       \frac{\partial_\phi w}{\sin\theta},
       \int_0^t E_\theta\,ds\right\rangle .

Here the brackets are solid-angle integrals divided by the fixed
absolute test-function integral. This is integration by parts of
the outward radial Faraday equation. It includes distributional
electric-curl contributions without differentiating the singular
electric trace. The saved affine exponential supplies both the
magnetic change and electric time integral; the unchanged linear
sheet law commutes with that integral. The zero window is retained
and gives exactly zero, rather than an undefined ratio.

Positive windows are compared using R_w(t)/t in T/s. Each reference
or response test uses its own nonzero fixed scale from the original
C=48, D=384, lower-field-degree-12288 pilot: the maximum over all saved
times and both knot-rate limits of the larger absolute normal-rate
and electric-curl side. The correction uses the larger of the two
total scales. Across these tests the reference scales range from
3.39013e-14 to 8.71013e-12 T/s, and the response scales from
4.88400e-14 to 4.82050e-9 T/s. Neither a refined trajectory nor a
small instantaneous physical term is used to renormalize the error.
This is an added measurement set, not a claim that its locations
were preregistered before the earlier pointwise results.

.. list-table:: Worst scaled residual over the 63 tests, percent of fixed scale
   :header-rows: 1

   * - Window (s)
     - D=768 response
     - D=1024 reference
     - D=1024 response
     - D=1024 correction
   * - 0.001
     - 0.00135240
     - 0.0000718982
     - 0.00136042
     - 0.00136564
   * - 0.01
     - 0.000639201
     - 0.0000719067
     - 0.000632580
     - 0.000541834
   * - 0.1
     - 0.0000798438
     - 0.0000719039
     - 0.0000727168
     - 0.0000702050
   * - 0.5
     - 0.0000197418
     - 0.0000719058
     - 0.0000207948
     - 0.0000209197

These numbers use electric quadrature 512 and normal continuation 6144,
with normal projection order 8192. The largest absolute mean residuals
of the fine reference and response are 3.16e-19 and 2.54e-17 T/s.
They occur in different tests from the worst scaled residuals. Over
the common positive windows, the joint state refinement changes the
two sides by at most 0.000134% of the corresponding frozen scales.
The small residual is not monotonically improved at every test; that
is reported rather than hidden by an average or by subtraction.
The parent replay also retains windows down to 1e-8 s, where its worst
response ratio is 0.01615%. Those earlier windows have not yet been
repeated for the fine state in this expanded measurement set.

Diagnostic convergence must be separated from state convergence.
Electric quadrature 128, 256 and 512 gives final two increment
maxima of 0.000945% for the reference and 0.0000215% for the response,
relative to the fixed scales. However, changing only the normal
continuation from 3072 to 6144 changes the response by 0.01917%.
That exceeds the stipulated 0.01% diagnostic-uncertainty allowance.
The table alone therefore does not pass the acceptance contract,
even though its residuals are below the 0.1% equation target.
It also covers neither all prescribed latitude centres and widths
nor the upper surface, volume or interfaces.

A further **diagnostic-only** refinement holds this same fine history
fixed and uses normal degrees 6144, 9216 and 12288, with projection
order 16384 and electric quadrature 512. The following maxima include
every positive window, all 63 tests and the separate total solutions.

.. list-table:: Normal-field evaluation refinement, percent of fixed scale
   :header-rows: 1

   * - Normal degree
     - Reference residual
     - Response residual
     - Correction residual
   * - 6144
     - 0.0000719067
     - 0.00135994
     - 0.00136517
   * - 9216
     - 0.0000719067
     - 0.0000759577
     - 0.0000767118
   * - 12288
     - 0.0000719067
     - 0.0000603821
     - 0.0000471295

The last two normal-degree increments are at most 0.001297% and
0.0001157% for the response and correction. Adding the larger of
these to the larger of the two electric-quadrature increments,
test by test, gives a maximum estimated uncertainty of 0.000945%
for the reference and 0.001297% for the response and correction.
The worst residual plus these contributions is respectively
0.000947%, 0.001349% and 0.001344%. These measured contributions
are below the 0.01% uncertainty and 0.1% equation budgets.

This is useful finite-scale evidence, not the entire uncertainty budget.
At normal degree 6144, doubling the projection quadrature from 8192 to
16384 changes the response by at most 0.00000209% of its scale.
That is only one projection-quadrature increment, at the lower of
the new normal cutoffs; it is not the required two-increment check
at the finest cutoff. Source quadrature and all other independent
acceptance refinements also retain their separate requirements.
The much larger pointwise startup error is not overwritten by these
different, resolved measurements. The results support a spatially
localized or oscillatory defect; they do not prove the complete weak
reconstruction or make every pointwise initial derivative bounded.

Reproduce the extended tests with ``check_mage_footprints.py`` and
``--extra-colatitudes 24 58 62 90 118 122 156 --half-widths 2``.
The fine run uses the assembly and startup replay named above,
``--normal-degrees 3072 6144 --normal-order 8192`` and
``--quadrature-orders 128 256 512``. The parent run uses its original
startup replay and the finest of those diagnostic choices. For fixed
scales, evaluate the original pilot without ``--startup-integrals``
using the same locations, width, normal degree and quadrature.
The three reports are
``/private/tmp/native-C192-D1024-B12288-startup-latitude-bands.json``,
``/private/tmp/native-C192-D768-startup-latitude-bands.json`` and
``/private/tmp/native-pilot-latitude-band-scales.json``. They retain
all signed terms, zero windows, per-test labels and source metadata.
They remain local evidence, not the durable native archive required
for release.
The normal-tail refinement report is
``/private/tmp/native-C192-D1024-B12288-startup-latitude-bands-q16384.json``;
use ``--normal-degrees 6144 9216 12288 --normal-order 16384
--quadrature-orders 512`` with the same history and measurements.

.. _gap-startup-loop-transport:

Independent gap loops and their transported seed defects
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A separate check integrates magnetic flux and electric circulation on
fixed spherical rectangles inside the gap, rather than differentiating
the ribbon-reconstructed electric field. The patch centres are
(theta, phi) = (25,17), (75,73), (100,153), (155,291) degrees, at
radii 7.2, 7.8, 8.6 and 7.6 Mm. Both angular half-widths are two
degrees. All four patches remain off the separating sheets; they
cover both caps and both halves of the closed-line region. Their
loops are not aligned with the magnetic ribbons.

For the time-integrated fields the independent Stokes balance is

.. math::

   R_\Sigma(t)=\int_\Sigma\Delta\mathbf b\cdot\mathbf n\,dS
      +\oint_{\partial\Sigma}\mathcal E\cdot d\boldsymbol\ell,
   \qquad \mathcal E=\int_0^t\mathbf E\,ds.

Both terms have units Wb. Dividing by the exact patch area and the
positive window length gives a mean residual in T/s; the initial
zero integral is kept separately. A manufactured field checks all
four edge signs, unequal angular widths, independent theta/phi
quadratures, both hemispheres and longitude wrapping on NumPy and
JAX. The saved-history test also verifies the physical radial
flux analytically and retains nonzero defects for incompatible
state/rate pairs. The gap calculation uses the full magnetic rate
in each ribbon and the actual lower electric law, not an electric
field adjusted to satisfy this loop test.

The first native calculation uses normal continuation 1536 and
patch quadrature order four. It does **not** give a passing gap
diagnostic. At 0.001 s its mean response residuals, in patch order,
are (-1.475e-14, 3.255e-13, -2.505e-14, -3.943e-13) T/s.
The second patch's error is about 6.96% of its local physical sides.
That local ratio is explanatory, not the frozen-pilot acceptance
normalization. Its two total solutions and all signed fluxes remain
in the report. In particular, the near-equilibrium reference must
not be divided by an almost-zero instantaneous magnetic change.

The conditional transport identity in
:ref:`gap-distributional-transport` provides a second, much cheaper
diagnosis. Map each patch to its lower seed footprint and integrate
the seed Faraday defect there. If the full ribbon equations and
magnetic solenoidality hold, then

.. math::

   R_\Sigma=s\,R_{\mathrm{seed}},

where s is the mapping's orientation. The southern closed patch
maps to a northern seed and has s=-1; the other three have s=+1.
No additional dipole-magnitude or radius factor multiplies this
**flux** relation. Such factors enter only when comparing the
area-normalized values. This prediction is not substituted for
the independently reconstructed gap field. The manufactured
saved-history test compares both integrals and includes a nonzero
transported defect.

With the same normal cutoff 1536, seed orders 64 and 128 change
the mean response prediction by at most 2.72e-21 T/s over the
positive windows. Its worst mean residual is 3.94237e-13 T/s.
The order-four independent gap result agrees with this converged
seed prediction to within 1.17e-16 T/s for the response. Thus a
large part of the apparent gap defect is inherited from the seed
at this coarse normal cutoff, rather than a new unexplained
failure of the inductive mapping. The reference comparison is
less satisfactory: its disagreement is up to 1.49e-17 T/s, while
the seed residual itself is at most 1.33e-18 T/s. This is not a
passing two-total test or a completed gap quadrature study.

Increasing only the seed's normal representation to degree 12288,
with projection quadrature 16384, exposes why both quadratures
must be controlled. Latitude orders 64 and 128 alias that higher
trace; order 128 gives a worst mean response defect of 7.19e-13
T/s, larger than the coarse-cutoff result. Orders 256 and 512
instead agree within 2.20e-23 T/s; a further increase to 1024
changes the response by at most 2.06e-23 T/s and the reference by
1.72e-23 T/s. Thus two final latitude-quadrature increments are
small, not merely one coincidental comparison. Order 512 gives the following
signed response means:

.. list-table:: Finer-normal seed defect transported to the original gap area, T/s
   :header-rows: 1

   * - Patch centre colatitude
     - Window 0.001 s
     - Window 0.5 s
   * - 25 degrees
     - -1.69422e-14
     - -9.29184e-17
   * - 75 degrees
     - 3.17153e-14
     - 2.36421e-16
   * - 100 degrees
     - -6.86358e-14
     - -4.67273e-16
   * - 155 degrees
     - 4.85876e-14
     - 2.48369e-16

The reference maximum is 1.33e-18 T/s. Compared with normal degree
1536, the response maximum decreases from 3.94e-13 to 6.86e-14 T/s,
but individual patches are nonmonotone, including the third patch.
These sharp-edged tests are different functionals from the C2 bands;
neither result substitutes for the other. Increasing magnetic cutoff
is not enough to assume convergence of these sharper measurements.
The full gap E has not been re-evaluated at this finer normal cutoff.

Evaluating these new seed-patch measurements on the original frozen
pilot supplies fixed scales by the same rule as the C2 tests: for
each total and patch, the maximum over all saved times and both
knot-rate limits of the larger absolute seed magnetic-flux rate
and seed electric circulation. In the original gap-area units,
the (reference, response) scales in T/s are respectively
(5.87431e-12, 3.72091e-10), (5.51120e-14, 3.86476e-12),
(3.37409e-13, 2.90509e-12), and (6.94428e-12, 3.12521e-9).
These are scales for the **seed** balance, not independently
measured physical-side scales for the full gap E balance.

The largest fine reference ratio is 0.00002963%. The fine response,
however, reaches **0.8206% and 2.3626%** in the second and third
patches at 0.001 s, above the 0.1% equation target. At 0.01 s
these are still 0.2960% and 0.7827%. By 0.1 s the largest raw
ratio is 0.08071%, but diagnostic normal-cutoff uncertainty is not
converged, so this is not a later-time pass either. The coarse
normal-cutoff maximum was 8.4186%; the reduced maximum does not
erase the nonmonotone third patch. These harmonic evaluations did
not establish a passing flux check, despite converged latitude
integration and the much smaller smooth-band residuals. The later
evaluation in :ref:`gap-newton-flux` separates this normal-evaluation
error from the finite-state defect.

The fine seed run holds longitude quadrature at eight points, with
latitude refined independently. At latitude order 128 it reproduces
the earlier 128-by-128 integral within 2.92e-23 T/s for the response.
This exploits the smooth, m<=3 longitude dependence of the present
axisymmetric-load case without claiming the same resolution suffices
for arbitrary longitude-dependent loads. The source field, time
history, patch edges and physical equations are unchanged.

The first gap evaluation takes about 1582 seconds on this host.
Its order-eight continuation was stopped after preserving the
order-four result, to prioritize normal-representation refinement
at the seed. The seed check takes about 50 seconds including
setup through order 128. These are different calculations, not
a claimed speedup of the same independent gap verification.
The patch diagnostic also permits separate latitude and longitude
orders, so resolving a high-degree latitude trace need not require
the same number of nodes in a smooth longitude integral. Both
orders remain explicit in its reports and independently refinable.

Reproduce with ``check_mage_gap_history.py``, the same fine assembly
and startup replay, ``--normal-degree 1536 --loop-orders 4``.
The seed counterpart uses ``--seed-loop-orders 64 128`` instead.
Reports are
``/private/tmp/native-C192-D1024-startup-gap-loops1536.json`` and
``/private/tmp/native-C192-D1024-startup-seed-loops1536-fine.json``.
The finer-normal report is
``/private/tmp/native-C192-D1024-startup-seed-loops12288-lon8.json``;
it uses ``--normal-degree 12288 --normal-order 16384
--seed-loop-orders 128 256 512 --loop-longitude-order 8``.
The final latitude check uses ``--seed-loop-orders 1024`` and is
saved as
``/private/tmp/native-C192-D1024-startup-seed-loops12288-lon8-q1024.json``.
The fixed-scale report is
``/private/tmp/native-pilot-seed-loop-scales.json``; use the original
pilot assembly without a startup replay, normal degree 1536 and
``--seed-loop-orders 256 --loop-longitude-order 8``.
The gap loop tests only a finite collection of radial flux balances
away from interfaces. Neither agreement with its transported seed
nor successful lower weak tests certify the complete volume or
interface reconstruction, or enable the guarded curved workflow.

.. _gap-newton-flux:

Cutoff-free magnetic flux at the seed
-------------------------------------

The preceding sharp-patch test mixes finite-state error with harmonic
truncation of its normal magnetic trace. A second evaluation separates
these errors without changing the state or the electric field. Let u
be the continuous regional potential jump, with units T, and S the
unit-sphere Newton single layer, whose eigenvalues are 1/(2l+1).
The free part of the lower normal trace is

.. math::

   b_{r,\mathrm{free}}=S(-\Delta_\Omega u),\qquad
   \mathbf A_t=-a\,\widehat{\mathbf r}\times\nabla_\Omega(Su),
   \qquad
   \int_\Sigma b_{r,\mathrm{free}}\,dS
      =\oint_{\partial\Sigma}\mathbf A_t\cdot d\boldsymbol\ell.

Here a is the sheet radius and A has units T m; the circulation
has units Wb. The sign follows from
curl_Omega(rhat cross grad_Omega f)=Delta_Omega f. Rotation
generators commute with S, so the vector can instead be calculated
by applying S to the Cartesian components of
``-rhat cross grad_Omega u``. Longitude is integrated analytically
through its Fourier channels. The remaining regional source integrals
use adaptive quadrature with the known logarithmic kernel subtracted
and integrated exactly. Source integrals at repeated latitudes are
reused; this is an exact geometric reuse, not interpolation.

This first-derivative source has no footprint delta because u is
continuous. The alternative direct normal integral uses its
distributional Laplacian and **must retain both footprint lines**.
The two calculations agree on finite patches for nonsmooth regional
test fields. Independent analytic l=1 and l=4 fields also verify the
vector components, signs and factors. The finite-gap image and upper
potential contributions are smooth; their existing harmonic area
integrals are added separately. No residual is fitted or subtracted.

For startup, integrate the unchanged saved magnetic change, not an
instantaneous rate in its place. Divide each positive-window change
by its duration before adaptive source quadrature, then restore that
duration; keep the initial zero window exactly. This prevents a tiny
window from being ignored solely because a much larger window is in
the same batch. Reference and response remain separate. The source
integrator's batched error estimate is **not** a flux-error bound:
refine source tolerance and patch-edge quadrature independently.

Enable this check with ``--seed-normal-tolerance`` together with
``--seed-loop-orders`` in ``check_mage_gap_history.py``. It removes
the free normal field's evaluation cutoff, not the finite regional
state space, nor the other approximations in its original solve.

Native result on the unchanged C=192, D=1024 history
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Keep the same four patches, fixed pilot scales and startup windows
0, 0.001, 0.01, 0.1 and 0.5 seconds. At source tolerance 1e-11 and
edge orders (16,16), the worst mean response residual is 3.46281e-16
T/s in the second patch. The third patch is 2.02123e-16 T/s.
Both occur in the 0.001-second window. In fixed-scale percentages:

.. list-table:: Same state and electric law; different magnetic evaluation
   :header-rows: 1

   * - Original gap patch
     - Harmonic normal degree 12288
     - Newton flux
   * - 75 degrees
     - 0.8206%
     - 0.008960%
   * - 100 degrees
     - 2.3626%
     - 0.006958%

The comparison uses converged integration of the former harmonic
trace, not its aliased low-order integral. Thus the improvement is
not an accidental choice of Gaussian nodes. It identifies a large
normal-field evaluation error in that sharp functional. It does not
reduce the state truncation error by altering the solution.

Latitude edge orders 4, 8 and 16 at source tolerance 1e-9 give two
final increments. Independently, tolerances 1e-9, 1e-10 and 1e-11
at edge order 16 give two source-integration increments. Take the
larger absolute increment at each patch/window for each refinement,
sum those uncertainties, and only then maximize the scaled result.
Longitude orders 4, 8 and 16 at latitude order 16 and tolerance
1e-11 supply another two increments. Their maxima are below
1.65e-8% for the reference and 3.28e-10% for the response.
Including all three measured contributions, the results are:

.. list-table:: Startup flux balance, percent of the fixed pilot scale
   :header-rows: 1

   * - Quantity
     - Reference
     - Response
     - Correction
   * - Worst residual
     - 0.00002987%
     - 0.008960%
     - 0.008961%
   * - Latitude/longitude/source uncertainty
     - 0.0002667%
     - 0.00003324%
     - 0.00003321%
   * - Worst residual plus uncertainty
     - 0.0002799%
     - 0.008982%
     - 0.008982%

The correction uses the larger of the two total scales, not its own
possibly tiny amplitude. These quantities are below the 0.1%
equation and 0.01% diagnostic-uncertainty targets for this subset.
The harmonic image remains at degree 1536 with the saved projection
order 4096. Evaluating its two smooth terms directly instead of
subtracting the free normal trace changes the mean flux by at most
2.47e-25 T/s for the response and 3.39e-35 T/s for the reference;
the code now uses that cancellation-free expression.

The result does **not** remove the pointwise startup defect.
Independently halve the electric-curl derivative step from 1e-4
to 5e-5 and 2.5e-5 radians, retaining the Newton normal integral
at tolerance 1e-11. The third seed's 0.001-second mean response
residual tends to 4.90045e-13 T/s; the last step changes it by
6.70e-18 T/s. It is not explained by that derivative step or the
free magnetic cutoff. This is consistent with much smaller finite
patch averages of an oscillatory defect, not with uniform pointwise
accuracy. No sample is discarded, no E is reconstructed from the
measured residual, and no smoothing is added to the model.

These tests resolve the earlier sharp **seed flux** failure, not
the full validation contract. Complete volume reconstruction,
interfaces, the full fixed measurement set and physical timescale
applicability remain separate requirements. In particular, the
orientation-transport identity is still not a replacement for an
independent, converged evaluation of the full gap E.

The report stem is
``/private/tmp/native-C192-D1024-startup-newton-seed-flux``.
The ``.json`` run uses ``--seed-loop-orders 4 8`` and tolerance
1e-9; ``-tol9-q16.json`` uses order 16 at that same tolerance;
``-tol10.json`` uses orders 8 and 16 at 1e-10; ``-tol11.json``
uses order 16 at 1e-11. All use ``--loop-longitude-order 8``,
the fine assembly and its unchanged exact startup replay from
:ref:`gap-startup-loop-transport`. Set ``--normal-degree 1536``
and ``--seed-normal-tolerance`` to the stated tolerance.
The ``-lon4.json`` and ``-lon16.json`` reports instead use the
indicated longitude order, latitude order 16 and tolerance 1e-11.
The point-derivative reports are
``/private/tmp/native-C192-D1024-startup-newton-seed-points-h5.json``
and ``-h25.json``; omit seed loops and use the corresponding
``--derivative-step``. These temporary records still need a durable
reproducibility archive; they do not complete gate G6.

.. _gap-normal-test-space:

Normal Faraday is present in the magnetic evolution
------------------------------------------------------

The remaining pointwise residual raises two different questions:
is an equation absent, or is a retained equation only resolved weakly?
The lower-potential rows give a direct answer to the first question.
Choose an admissible magnetic test with lower potential jump
``delta u=psi``, zero upper potential and zero current coordinates.
Including the regular potential region below the ionosphere, Green's
identity and the sheet-current definition give

.. math::

   (\mathbf b_\psi,\dot{\mathbf b})_H
      ={a^3\over\mu_0}\int_{S^2}\psi\,\dot b_{r,I}\,d\Omega,
   \qquad
   \mathbf K_\psi
      =-{1\over\mu_0}\widehat{\mathbf r}\times\nabla_\Omega\psi,

   \int_I\mathbf K_\psi\cdot\mathbf E_I\,dS
      ={a^3\over\mu_0}\int_{S^2}
          \psi\,\operatorname{curl}_S\mathbf E_{I,t}\,d\Omega.

The test has no upper tangential magnetic trace, hence no upper work.
Its magnetic evolution row is therefore precisely

.. math::

   \boxed{\int_{S^2}\psi\,
      (\dot b_{r,I}+\operatorname{curl}_S\mathbf E_{I,t})\,d\Omega=0.}

The same statement holds for magnetic changes and time-integrated E.
It is not merely the scalar energy equation obtained by using the
solution itself as a single test. Every retained lower-potential
coordinate supplies a separate test. The omitted constant potential
is a gauge; total normal flux is separately zero by magnetic
solenoidality, and the sphere integral of a curl is zero.

Integration by parts is understood distributionally at a footprint.
It retains the line term in curl E when tangential E jumps; deleting
that term would change the equation. Extending the statement to an
arbitrary singular energy-space solution still requires the trace
and reconstruction qualifications stated earlier.

``test_lower_potential_test_rows_are_weak_normal_faraday`` checks
the equality of these two residuals using independent surface
quadrature, arbitrary magnetic rates, and both gradient and rotated-
gradient electric fields. The manufactured residual is deliberately
nonzero; reversing the curl sign fails the check. Both NumPy and JAX
pass. This protects signs, the sheet-radius factor and the meaning
of the lower rows; it is not a native convergence theorem.

In the finite approximation, this identity controls only the chosen
test space, with additional errors from form assembly. It does not
force the unprojected residual to vanish at every point. Conversely,
a nonzero pointwise residual cannot simply be dismissed: its size,
spatial scale and behavior under independent refinement must be
measured. An exact matrix exponential removes neither spatial
truncation nor assembly error.

Controlled spatial re-solves and residual neighborhoods
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Restrict one fixed C=192, D=1024, lower-current-field-degree-12288
assembly to nested closed-region degrees 384, 512 and 768. Restrict
the physical H, both boundary-work forms and the incoming forcing,
not a previously computed solution. Re-solve the reference equilibrium
and both load histories in each space. Compare with the existing
D=1024 history at the same five startup offsets. Cap degree, current
space, upper potential, both magnetic boundary tables, conductances,
input fit and all form quadratures remain fixed. No smoothing, ramp,
extra constraint or damping is introduced.

The lower-row time-integrated algebraic residuals are below 8e-12
relative to the full Fourier block's magnetic/forcing/work norms.
This confirms the saved ODE is accurately integrated; it is **not**
an independent spatial-equation accuracy claim or a pointwise scale.

Evaluate the cutoff-free Newton normal field at tolerance 1e-11,
with electric-curl step 2.5e-5 radians. Around each original seed,
retain offsets -0.08, -0.06, ..., 0.08 degrees in colatitude at fixed
longitude. The original seed remains the central point; these added
measurements do not move it or the existing flux patches. The two
difficult lower seeds are at colatitudes 61.856086 and 58.888993
degrees, longitudes 73 and 153 degrees. Both are on closed lines,
away from the footprint at 55.5138 degrees.

.. list-table:: Largest absolute 1 ms mean response residual over nine fixed points, T/s
   :header-rows: 1

   * - Closed degree D
     - Neighborhood at 61.856086 degrees
     - Neighborhood at 58.888993 degrees
   * - 384
     - 8.54774e-12
     - 2.35895e-11
   * - 512
     - 2.83122e-12
     - 7.82383e-12
   * - 768
     - 3.49136e-13
     - 9.38641e-13
   * - 1024
     - 1.91640e-13
     - 5.32518e-13

Both sampled maxima decrease monotonically, by factors 44.6 and
44.3 from the coarsest to finest space. The corresponding sampled
RMS values also decrease at every level. At 0.01 seconds the
maxima improve by about 13.9 times; at 0.1 seconds by 8.2 and
10.2 times. These are maxima over the declared points, not proven
suprema of the entire neighborhoods or convergence rates.

Single-point values can be misleading. For example, the second
neighborhood's centre residual at 0.01 seconds is 2.535e-14 at
D=512, increases to 6.914e-14 at D=768, and then decreases to
2.722e-14 at D=1024. Its neighborhood maximum nevertheless decreases
at every level. A fortuitous phase cancellation at the centre
must not be interpreted as better spatial resolution.

At D=1024 the first neighborhood has two sign changes across the
nine samples, and the second has four. For the highest closed
Legendre modes, with x=cos(theta)/c and c=sqrt(1-a/R), the usual
interior oscillation phase gives a local wavelength estimate

.. math::

   \Delta\theta\simeq
      {2\pi c\sqrt{1-x^2}\over(D+3/2)\sin\theta}.

This uses the leading Jacobi/Legendre phase in
`DLMF 18.15.4_5 <https://dlmf.nist.gov/18.15.E4_5>`_, with the
closed coordinate x in place of the spherical cosine.
It is about 0.125 and 0.095 degrees at the two centres, consistent
with the observed rapid sign changes. This is an asymptotic
interpretation of the measured pattern, not a fitted correction
or an assumed residual bound. Together with the controlled
re-solves it supports an unresolved oscillatory component of the
weak approximation, rather than an absent normal-Faraday equation.

A distinct, smaller reference residual does not monotonically
disappear under this closed-space refinement. Its worst sampled
value changes from 1.36e-15 to 9.30e-16 T/s; degree 768 is slightly
better than degree 1024. Caps were not refined in this experiment.
Do not conceal this floor with the much larger response improvement.

To isolate another approximation, retain the D=1024 state and vary
only the lower current-field evaluation. Normal magnetic change and
the potential contribution to E are unchanged. Compute directly

.. math::

   \delta r=\operatorname{curl}_S
       \left(R\,\delta\mathbf K_{\rm current}\right)

using the saved time-averaged current coordinates. Thus there is
no repeated normal-field evaluation or re-solved history hidden in
this comparison. The largest sampled reference residual in the
second closed neighborhood is approximately 1.471e-14, 3.496e-15
and 9.299e-16 T/s at current-field degrees 3072, 6144 and 12288.
The last two tables use the same radial Green quadrature, but their
angular source orders are 4096 and 8192; the first uses its separately
recorded rules. This comparison therefore does not isolate harmonic
degree alone. The 6144-to-12288 change in the
evaluated response residual is at most 3.32e-15 T/s, much smaller
than the early 5.33e-13 T/s spatial residual but relevant to the
later-time and reference floor. This is evidence of evaluation
sensitivity, not a proof that the infinite-degree current trace is
known, or a substitute for re-solving when its assembly changes.

The investigation therefore identifies **two numerical limitations**:
the dominant early closed-region truncation error, and a smaller
current-field evaluation floor. It provides positive convergence
evidence without proving uniform pointwise accuracy, resolving every
interface, or certifying the full curved workflow. The finite-area
checks and the physical slow-evolution qualification retain their
previous scope. No physical equation was changed in this study.

Reproduction records are the driver
``/private/tmp/controlled_seed_refinement.py`` and the common forms
``/private/tmp/native-joint-C192-D1024-B12288-matrices.npz``.
The driver verifies the assembly's source hashes and records the
forms file's SHA-256 in each startup-only checkpoint. Output stems
are ``/private/tmp/native-controlled-C192-D{D}-B12288`` with
``-checkpoint.npz``, ``-startup.npz`` and ``-neighborhoods.json``.
Audit each pair with ``check_mage_gap_history.py``,
``--seed-normal-tolerance 1e-11 --derivative-step 2.5e-5`` and
``--seed-offsets -0.08 -0.06 -0.04 -0.02 0 0.02 0.04 0.06 0.08``.
The fine report is ``/private/tmp/native-C192-D1024-seed-neighborhoods.json``.
The evaluation-only current comparison is reproducible with
``/private/tmp/check_current_trace_floor.py`` and is recorded in
``/private/tmp/native-C192-D1024-current-trace-floor.json``.
These records still require durable archiving under gate G6.

.. _gap-current-cubic-tails:

Resolving the next current-field boundary tails
------------------------------------------------

The evaluation floor above motivates improving the known singular
profiles, not filtering the solution or adding magnetic coordinates.
``inner_current_singularities`` now retains the next sheet terms and
the regular volume-current endpoint jump. It still subtracts their
exact SH coefficients and adds their actual gradients. Every retained
coefficient is unchanged; only the unresolved boundary-field tail is
evaluated differently. Higher tails still require refinement.

The sheet correction follows from the spherical Poisson problem,
not a fit to its computed coefficients. At either lower footprint
write :math:`x=\theta-\theta_h`, :math:`z=\log(r/a)`,
:math:`q=\cot\theta_h`, :math:`k=1/(2q)` and
:math:`h=k/(4\cos^2\theta_h)`. The separator expands as
:math:`x=kz+hz^2+O(z^3)`. For a longitude Fourier mode m, the
Neumann potential satisfies

.. math::

   \left[\partial_z^2+\partial_z+\partial_x^2
     +\cot(\theta_h+x)\partial_x
     -m^2\csc^2(\theta_h+x)\right]\chi=S,
   \qquad \partial_z\chi|_{z=0}=0.

The local source, per increasing-theta sheet coordinate and longitude
phase derivative, is

.. math::

   S={1\over\sin^2\theta_h}
       (1+u x+v z+\cdots)H(x-kz-hz^2-\cdots).

Here :math:`(u,v)=(-2q,0)` for the paired sheet and
:math:`(u,v)=(mq,-1-m/2)` for the independently terminating sheet.
Hemisphere orientation is carried by the actual signed jump. The
boundary CF potential is :math:`p=\psi-\chi`, where
:math:`\Delta_\Omega\psi=S(x,0)`. After the leading quadratic
terms, its cubic Fourier coefficient for positive frequency is
:math:`C/(\sin^2\theta_h\,\xi^4)`, with

.. math::

   w=1+ik,\qquad
   C=(u-q)(1-w^{-1})-2h w^{-3}
       +{i\over4w^2}+{i\over2w}.

Using the convention :math:`\widehat f(\xi)=\int f(x)e^{-i\xi x}dx`,
the corresponding nonsmooth terms are

.. math::

   p_3(x)={1\over\sin^2\theta_h}
       \left({\operatorname{Re}C\over12}|x|^3
        -{\operatorname{Im}C\over6\pi}x^3\log|x|\right).

Smooth polynomial terms do not determine this tail. The implementation
converts to :math:`\mu-\cos\theta_h` and retains a regular polar
factor :math:`\sin^m\theta`; importantly, it subtracts the cubic
contribution already supplied by the previous quadratic profiles
under that conversion. The complex number C is a Fourier symbol used
only during setup, not a complex magnetic state.

There is also a volume-current term that the leading cap cusp does
not contain. The cap polynomial has
:math:`P(u)/u=P(0)/u+P'(0)+O(u)`. The mismatch
:math:`P'(0)-P_{\rm closed}(f_c)` makes a ramp in the primitive
source at the separator. For a ramp :math:`L(x-kz)H(x-kz)`, the
same Neumann calculation gives cubic coefficient
:math:`L(1-w^{-1})/\xi^4`. Its amplitude is obtained from the
current basis endpoints, not by taking numerical derivatives of a
singular current or estimating a jump from field samples.

Independent radial Green integrals check both sheet families. For
a/R=1.3/2.4 and m through 3, the paired-sheet relative coefficient
error over degrees 257--512 falls from 0.03482 to 0.001776;
over 513--1024 it falls from 0.01773 to 0.0004431. The terminating
sheet errors in those bands fall from 0.02165 to 0.001087 and
from 0.01058 to 0.0002760. The approximately fourfold improvement
between bands is the expected next-order behavior; it is not a
bound on the full magnetic field. Automated checks also use the
native-like radius ratio 1.47, independent split quadrature for the
profile moments and gradients, and separate cap/closed volume
current modes. All run on NumPy and JAX.

These changes belong to the experimental boundary evaluator. They
do not make the volume reconstruction exact, prove interface
compatibility, or enable the ordinary curved Simulation. A changed
boundary-work form still requires a re-solve; re-evaluating an old
history is only an evaluation-convergence check.

The power-profile moments now use a linear-cost recurrence rather
than separately evaluating each Jacobi polynomial. For
:math:`\alpha=p+1` and :math:`c=\cos\theta_h`, set

.. math::

   M_n=\int_c^1(\mu-c)^p P_n(\mu)\,d\mu,\qquad
   M_0={(1-c)^\alpha\over\alpha},\qquad
   M_1=M_0{\alpha+c\over\alpha+1},

   M_n={(2n-1)cM_{n-1}-(n-\alpha-1)M_{n-2}\over n+\alpha}.

This is the same scaled Jacobi identity, not a new approximation.
Independent Jacobi evaluations through degree 12288 agree within
the tested relative tolerance of 1e-9, including the tiny high-degree
moments. For the whole sequence through that degree, one measured
single-thread setup took 0.373 seconds with separate Jacobi calls
and 0.00526 seconds with the recurrence. That roughly 70-fold
speedup concerns **this moment calculation**, not the simulation
or full boundary preparation.

On the unchanged C=192, D=1024 startup history, the cubic-tail
evaluation gives the following largest absolute time-mean reference
residual across all 36 fixed neighborhood points and four positive
windows. The Newton normal field and potential part of E are held
fixed; lower current-field degree is the varied evaluation parameter.
The pre-existing degree-3072 volume table uses radial quadrature 512;
the last two use the same radial rule of 256, but angular source orders
4096 and 8192. Thus neither increment isolates degree at fixed table
quadrature. A later control in :doc:`gap_validation` truncates a single
table instead. Paired and
terminating sheet Green integrals use order 600 throughout.

.. list-table:: Reference normal-Faraday residual, T/s
   :header-rows: 1

   * - Current-field degree
     - Previous leading tails
     - Including cubic tails
   * - 3072
     - 1.47059e-14
     - 1.94548e-15
   * - 6144
     - 3.49634e-15
     - 4.43974e-16
   * - 12288
     - 9.29933e-16
     - 1.49472e-16

The 6144-to-12288 evaluation increment drops from 4.146e-15
to 3.169e-16 T/s for the reference, and from 3.314e-15 to
2.529e-16 T/s for the response: about thirteenfold in both cases.
The maximum early response residual changes only from 5.32517e-13
to 5.31893e-13 T/s. This is the expected separation of an improved
current trace from the dominant closed-state truncation; it is not
evidence that the latter error has been fixed. No convergence
threshold is relaxed and no failing point is removed.

The native report stems are
``/private/tmp/native-C192-D1024-cubic-seed-neighborhoods.json``
and ``/private/tmp/native-C192-D1024-cubic-current-trace-floor.json``.
Repeat the preceding neighborhood command with the updated boundary
evaluator. The evaluation-only comparison is
``/private/tmp/check_current_trace_floor.py REPORT --output OUTPUT``.
The separately repeated neighborhood run using the linear moment
recurrence is
``/private/tmp/native-C192-D1024-cubic-recurrence-seed-neighborhoods.json``.
It reproduces the Jacobi-based mean residuals within 2.71e-19 T/s;
the table above uses this final evaluator and its matching
``/private/tmp/native-C192-D1024-cubic-recurrence-current-trace-floor.json``.
These temporary records do not complete the durable archive or G6.

.. _gap-closed-endpoint-space:

Closed-region endpoint resolution and the initial layer
--------------------------------------------------------

The previous current-field correction leaves the dominant early-time
response defect nearly unchanged. The next experiment changes only the
lower-potential trial space within the same saved fine physical forms.
It does not alter the induction equations, input, conductances, exterior
load or current coordinates.

Why an initial spatial layer is possible without new physics
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A local planar benchmark isolates the high-frequency sheet mechanism.
Let :math:`\xi=x/L` be periodic, let the magnetic fields above and below
the sheet be potential, and let the background field be vertical.
For a cosine mode of the magnetic-potential jump U, in T m,

.. math::

   V^\pm=\pm {U_n(t)\over2}\cos(n\xi)e^{-n|z|/L},\qquad
   B_{z,n}={nU_n\over2L},\qquad
   K_{y,n}={nU_n\over\mu_0L}.

The sheet has resistance :math:`\eta>0` and a held additive electric
drive :math:`E_f=F\operatorname{sign}(\sin\xi)`, switched on at t=0.
With :math:`\mathbf E=E_y\widehat{\mathbf y}`, ideality is automatic.
Ohm's law and surface Faraday give, for positive odd n,

.. math::

   E_n=\eta K_{y,n}+{4F\over\pi n},\qquad
   \dot U_n=-2E_n,\qquad
   \nu={2\eta\over\mu_0L},

   U_n=-{4\mu_0 LF\over\pi\eta n^2}(1-e^{-\nu nt}),\qquad
   E_n={4F\over\pi n}e^{-\nu nt}.

The rate :math:`\nu` has units 1/s. The electric field has the closed
form, for positive time,

.. math::

   E_y(\xi,t)={2F\over\pi}
       \arctan{\sin\xi\over\sinh(\nu t)}.

Thus the governing equations themselves produce a layer of angular
width of order :math:`\nu t`. This is the Poisson semigroup
:math:`e^{-\nu|D|t}`, not a heat operator
:math:`e^{-\nu|D|^2t}` or added smoothing. At every fixed point away
from an interface, E approaches the applied step as t tends to zero.
Convergence is not uniform through that interface.

Off the interfaces, the normal magnetic change is

.. math::

   B_z(\xi,t)={F\over\pi\nu L}
       \left[\log\left(1+{\sinh^2(\nu t/2)\over\cos^2(\xi/2)}\right)
            -\log\left(1+{\sinh^2(\nu t/2)\over\sin^2(\xi/2)}\right)\right].

It tends continuously to zero at each fixed off-interface point and
obeys :math:`B_z(t)=-\int_0^t\partial_xE_y\,ds`. The magnetic
energy per period and unit y length is
:math:`\sum_n\pi nU_n^2/(4\mu_0)`. Its change tends to zero because
the series is bounded by a constant times :math:`\sum n^{-3}`.
Likewise the sheet-current squared norm is bounded by a constant
times :math:`\sum n^{-2}` and tends to zero. This establishes
magnetic-energy and L2-current continuity in this example, even though
pointwise limits at the singular interfaces do not commute with t=0.
At positive time the idealized magnetic normal trace is logarithmically
singular there. Finite magnetic energy is not a bounded-field claim.

Extending the modal E with :math:`e^{-n|z|/L}` satisfies volume
Faraday in both half-spaces; b is solenoidal and current-free there.
The work identity is

.. math::

   {d\mathcal E_B\over dt}
      =-\pi L\sum_n (\eta K_{y,n}^2+E_{f,n}K_{y,n}).

``test_local_inductive_layer.py`` checks these statements with
independent spatial differences and time quadrature, and exercises
the actual gap-history integrator against the exact modal solution
on NumPy and JAX. This demonstrates a consistent inertia-free
startup mechanism. It is **not** a solution of the full dipole gap,
its Hall/current coupling or its upper impedance, and does not
remove the physical slow-evolution qualification.

A compact endpoint trial space in the unchanged native forms
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The closed region uses :math:`x=\cos\theta/c` and integrated Legendre
polynomials. Retain their low degrees and add both endpoint versions
of the following fixed profiles, with their endpoint-interpolating
linear function removed:

.. math::

   (1-x)\log(1-x),\quad (1-x)^{3/2},\quad
   (1-x)^2\log(1-x),\quad (1-x)^{5/2},\quad
   (1-x)^3\log(1-x).

These are geometry-only trial shapes with square-integrable first
derivatives, motivated by endpoint powers/logarithms and the initial
layer. They are not asserted to be the complete local expansion of
the native solution. There is no chosen sheet width, temporal ramp,
load-dependent basis, residual fit or data-trained reduction.

Project them into the parent D=1024 polynomial space. Remove the
already retained low polynomial coordinates and apply QR to the
normalized tails. QR only changes coordinates; no singular values
or modes are discarded. ``closed_endpoint_embedding`` computes their
moments and logarithmic moments analytically. Independent derivative
integrals test the projected space. This experiment tests the benefit
of a compact **finite-polynomial subspace**, not exact singular-field
evaluation. The parent projection degree still needs independent
refinement before adopting this as a final representation.
The subsequent independent-cutoff experiment below removes the fixed
parent-form restriction, but still uses finite polynomial profiles.

For the injection T, form

.. math::

   H_{\rm trial}=T^THT,\qquad
   W_{\rm trial}=T^TWT,\qquad
   F_{\rm trial}=T^TF.

Re-solve the reference equilibrium and both held-input histories.
Do not project an already solved trajectory. Caps, current coordinates,
upper potentials, physical forms and forcing remain fixed. Expand the
result back to the parent's coordinates for the existing independent
Newton, sheet-law, neighborhood and footprint checks. No projected
evolution equation substitutes for those measurements.

All following comparisons use the cubic current-field evaluator,
Newton tolerance 1e-11, derivative step 2.5e-5 radians, the same
36 neighborhood probes and the four positive startup windows. They
check both total solutions separately. For D=384, four endpoint
profiles add 28 coordinates, and all ten add 70, to the original
8644-coordinate problem. The full D=1024 problem has 13124.

.. list-table:: Largest sampled mean response residual, T/s
   :header-rows: 1

   * - Trial space
     - 0.001 s
     - 0.01 s
     - 0.1 s
     - 0.5 s
   * - D=384
     - 2.35894e-11
     - 4.80150e-13
     - 3.88407e-14
     - 8.12359e-15
   * - D=384 plus four endpoint profiles
     - 8.80408e-12
     - 3.05461e-14
     - 2.93668e-15
     - 5.71104e-16
   * - D=384 plus ten endpoint profiles
     - 1.31542e-12
     - 3.48071e-14
     - 3.53653e-15
     - 7.45740e-16
   * - D=512 plus ten endpoint profiles
     - 1.02318e-12
     - 3.54424e-14
     - 3.52836e-15
     - 7.54503e-16
   * - Full D=1024
     - 5.31893e-13
     - 3.50136e-14
     - 3.37000e-15
     - 7.40611e-16

The ten-profile enrichment improves the 1 ms maximum by 17.9 times
for less than 1% more coordinates than D=384. Its largest reference
residual is 1.018e-16 T/s, compared with 6.598e-16 without enrichment.
Later-time point residuals are not monotone in the number of profiles;
do not select a space merely for its smallest sampled cancellation.
Increasing the retained degree to 512 within the enriched space gives
9610 coordinates and improves its 1 ms maximum further, but still does
not reproduce the full parent residual. Its integrated algebraic
residual is below 7.5e-12 of the sum of the magnetic, boundary-work and
incoming-term norms. This only checks the finite trial equations, not
pointwise Faraday. The scaled tail matrices' condition numbers before
QR are about 8.1e3 and 2.4e4 at retained degrees 384 and 512. No
rank truncation or physical regularization is used.
In the common physical magnetic norm, the enriched total response
at 1 ms differs from the full D=1024 state by about 3.45e-10 relative
to that total state; its response *change* differs by 8.23e-6 relative
to the fine change. Reference changes are essentially equilibrium
roundoff and are not assigned a relative accuracy from that tiny
denominator. Small magnetic-state differences alone do not certify
derivative accuracy.

The 1 ms mean footprint E-phi jump decreases from 4.86217e-5 V/m
to 5.47700e-6 V/m; the full D=1024 result is 5.39715e-6 V/m.
This is a useful additional check, not zero jump or an interface pass.
The four-profile value, 5.10978e-6 V/m, is slightly smaller; again,
nonmonotone finite measurements do not establish convergence by themselves.

The versioned reproduction driver is
``scripts/tools/check_mage_endpoint_space.py``. Supply the fine
assembly and its ``-matrices.npz`` file as positional arguments,
``--base-degree 384 --profile-pairs 5`` (or 2), and an output prefix.
It records the forms hash, trial definition and coordinate count,
and writes startup-only checkpoint/replay pairs compatible with
``check_mage_gap_history.py``. The experiment records have stems
``/private/tmp/native-endpoint-D384-P2`` and
``/private/tmp/native-endpoint-D384-P5``, with ``-checkpoint.npz``,
``-startup.npz`` and ``-neighborhoods.json`` suffixes. The unenriched
control is ``/private/tmp/native-controlled-C192-D384-cubic-neighborhoods.json``.
The further retained-degree refinement has stem
``/private/tmp/native-endpoint-D512-P5``. A replay of the versioned
driver uses ``/private/tmp/native-endpoint-D384-P5-verified``.
That replay reproduces all saved states, rates, changes and integrals
bit for bit. Its integrated algebraic residual is below 1.55e-11
of the physical-term norm sum; the independent residuals above are
not inferred from this algebraic check.

This was a promising representation experiment, not a new supported
Simulation option. The next experiment addresses its fixed-parent
restriction. The complete validation contract and durable numerical
archive remain distinct requirements.

.. _gap-independent-endpoint-cutoff:

Independent endpoint cutoffs with direct compact assembly
-----------------------------------------------------------

The following experiment removes the fixed D=1024 parent-form
restriction above. It does not yet replace the projected endpoint
profiles with exact singular functions. That distinction matters:
the exact logarithmic profiles have unbounded endpoint derivatives,
so their interface treatment cannot reuse a finite derivative-jump
formula without a new distributional argument.

Keep the same 384 low closed degrees and ten endpoint profiles per
real phase, but project the profiles to degrees 1024, 1536 and 2048.
All three problems have **8714 independently evolved coordinates**.
Keep C=192 caps, the current space and its magnetic energy, the upper
potential space, native inputs and both boundary laws fixed. Contract
the lower profiles before evaluating their continuation and gradients.
Directly assemble the Newton magnetic energy and both boundary works;
do not inherit the parent's lower-potential matrix entries. Retain
quadrature orders 3072 for energy and 3200 for the lower work, the
degree-12288 lower current-field table with analytic cubic tails, and
the existing upper quadrature. Re-solve each reference equilibrium and
both held-load histories at 0, 0.001, 0.01, 0.1 and 0.5 seconds.

This is the same bilinear form on a different finite trial space:
linearity makes direct assembly equivalent to congruence of a fully
assembled polynomial problem at the same cutoff. Independent tests
check this for continuation, gradients, magnetic energy, the complete
nonsymmetric Hall form, footprint jumps and the Newton trace, on
NumPy and JAX. A small physical gap also checks the assembled forms
and the compact checkpoint/replay/interface-audit workflow. The native
cutoff experiment requires no large full polynomial evolution matrices.
Only the small field batch is expanded for the independent Newton
diagnostic; no finite cutoff is concealed in the metadata.

The fresh D=1024 control is not bitwise identical to the earlier
fixed-form experiment, which predates the cubic-tail work reassembly.
Its total response differs by 1.62e-9 in relative magnetic norm at
1 ms; its response *change* differs by 2.58e-8. These are controls on
the reassembly, not claims about spatial derivative accuracy.
The integrated algebraic residual is below 2.24e-11 of the sum of
physical-term norms across all three cutoffs. No physical equation
residual is inferred from that small number.

.. list-table:: Largest sampled mean response footprint jump, V/m
   :header-rows: 1

   * - Endpoint projection degree
     - 0.001 s
     - 0.01 s
     - 0.1 s
     - 0.5 s
   * - 1024
     - 5.47680e-6
     - 5.37178e-7
     - 5.33518e-8
     - 1.11906e-8
   * - 1536
     - 2.51246e-6
     - 2.51282e-7
     - 2.51526e-8
     - 7.19754e-9
   * - 2048
     - 1.39645e-6
     - 1.53180e-7
     - 1.52914e-8
     - 5.27115e-9

These are integrals divided by their positive duration, not the
instantaneous right limit at the load switch. Their decrease is
evidence of cutoff dependence and improved interface resolution,
not a zero-jump claim or a substitute for weak footprint Faraday.
The normalized endpoint-tail condition number before QR decreases
from 8074 to 3251 to 2195. QR keeps all ten profiles; no rank threshold,
regularization, endpoint width or modified load is introduced.

The independent Newton normal trace and differentiated sheet field
give the following maxima over the same 36 off-interface probes.

.. list-table:: Largest sampled mean response Faraday residual, T/s
   :header-rows: 1

   * - Endpoint projection degree
     - 0.001 s
     - 0.01 s
     - 0.1 s
     - 0.5 s
   * - 1024
     - 1.31542e-12
     - 3.48292e-14
     - 3.55927e-15
     - 7.70271e-16
   * - 1536
     - 6.06925e-13
     - 1.40116e-14
     - 1.26136e-15
     - 2.56436e-16
   * - 2048
     - 7.60652e-13
     - 7.66728e-15
     - 6.37447e-16
     - 1.61788e-16

The 1 ms maximum and RMS are **not monotone**: the RMS changes from
4.60512e-13 through 1.73567e-13 to 2.38724e-13 T/s. The ten profiles
plus retained low space therefore cannot be called converged from
this experiment. The largest reference mean residual stays below
1.20e-16 T/s, but is also not strictly monotone. Later-time improvement
must not conceal the initial-layer limitation.

At cutoff 2048, independent Newton energy quadrature on 19 actual
fields (both total states, response rates and mean changes) differs
from the saved order-3072 Gram by at most 1.39214e-4 at order 2304
and 5.44952e-5 at order 4096, after normalizing each field to unit
saved energy norm. Repeating order 3072 agrees to 1.33e-12.
This measures the Gram on those fields, not the energy operator norm
on every possible direction; it is not an error bound on pointwise
Faraday or a re-solve with finer energy quadrature.

The independent fixed-width tests give a different, complementary
measurement. With normal degree 3072 and quadrature order 512, the
largest mean response residuals at cutoff 2048 are 1.22583e-16 T/s
in the 2-degree bands and 2.39209e-18 T/s in the 5-degree bands.
At cutoff 1536 they are 1.22212e-16 and 2.41513e-18 T/s.
These finite-area measurements do not imply small pointwise error.
Normal degree 1536 gives appreciably different results; the normal
cutoff and the independent integration error must remain visible.
Only two normal cutoffs were tested here, not the full acceptance
contract's two final refinement increments.

There is also a separate limitation in the **volume representation**.
Holding the cutoff-2048 solved state fixed, refine only its harmonic
continuation and compare the magnetic jump used by the actual sheet
law with the jump of the reconstructed volume field at the same four
fixed boundary probes. For the 1 ms mean response, the largest
potential-part disagreement is:

.. list-table:: Same state, independently refined magnetic continuation
   :header-rows: 1

   * - Normal/continuation degree
     - Lower tangential jump error, T/s
     - Missing fraction of potential-change energy
   * - 1536
     - 2.26265e-10
     - 3.04294e-3
   * - 3072
     - 1.48698e-10
     - 2.18044e-3
   * - 6144
     - 1.43713e-10
     - 1.43611e-3

Projection quadrature is 4096, 8192 and 16384 respectively. These
changes affect the evaluation only, not the solved state. At the
same probes the current contribution to the lower magnetic-trace
disagreement is below 4.75e-16 T/s, far smaller. The potential
continuation remains insufficient even at degree 6144. Its energy
deficit is a diagnostic finite-cutoff difference, not a rigorous
missing-tail bound, since the saved physical metric also has the
independently measured quadrature uncertainty above.

Thus a better lower-boundary representation does **not** by itself
validate the gap reconstruction. Interpreting a ribbon result based
on the degree-1536 volume field as the exact magnetic field of this
solved state would mix different approximations. A directly evaluated
layer potential, or a demonstrably converged continuation, is needed
before such a test can adjudicate the remaining gap equations. This
experiment supplies neither a proof of full validity nor evidence
that changing the upper physical law is required.

Reproduction uses ``scripts/tools/check_mage_resolution.py`` with
``/private/tmp/native-joint-C192-D1024-B12288-D1024-assembly.npz``
as parent, and the following options::

   --degrees D --cap-degree 192 --energy-order 3072 --work-order 3200
   --endpoint-base-degree 384 --profile-pairs 5
   --startup-offsets 0 .001 .01 .1 .5
   --prefix /private/tmp/native-direct-endpoint-DD-B384-P5

Here D takes 1024, 1536 or 2048; replace DD in the filename with
``D1024``, ``D1536`` or ``D2048``. Each stem has ``-matrices.npz``,
``-checkpoint.npz`` and ``-startup.npz`` outputs. Source checksums,
quadrature controls, exact coordinate embedding and residual terms
are saved. ``check_mage_gap_history.py`` reads these compact states
directly, retaining the same 36 seed-neighborhood probes, analytic
footprint jumps, nine endpoint ribbons and four interior probes.
Its reports have the same stems and ``-audit.json`` suffixes.
Those three reports are explicitly **partial**. All seed, interface
jump and magnetic-trace checks completed. Only the cutoff-1024
endpoint-ribbon check completed; the others and all interior curl
checks were intentionally interrupted after the independent trace
study exposed the underresolved continuation. No completed volume
validation is claimed. The saved measurements were retained unchanged
and annotated with the termination reason. The driver now records
requested checks and an explicit completion flag, so a partially
written report cannot masquerade as a completed audit.
The separate ``-traces3072.json`` and ``-traces6144.json`` runs on
the cutoff-2048 state completed, using normal quadratures 8192 and
16384 respectively and ``--boundary-traces`` without ribbon checks.
The separate ``-weak.json`` reports use ``check_mage_footprints.py``
on 2- and 5-degree bands, normal degrees 1536/3072 and independent
quadrature orders 128/256/512. The fine ``-energy.json`` report uses
``check_mage_energy.py`` on actual total states, response rates and
mean changes at quadrature orders 2304/3072/4096.

All 205 targeted NumPy/JAX tests passed for this implementation; the
small compact native-style workflow additionally checks full physical
form congruence and serialization. These tests validate the machinery
and named identities, not the unpassed native reconstruction gate.

The native artifacts still need a durable archive. This experimental
refinement does not enable the ordinary curved ``Simulation`` or
establish the unquantified slow-evolution physical regime.

.. _gap-direct-potential-field:

Direct lower-potential field, without harmonic continuation
-----------------------------------------------------------

The regional potential jump is already a magnetic state, not merely
a collection of fitted SH coefficients. Its free-space magnetic field
can be evaluated from the equivalent spherical current sheet:

.. math::

   \mu_0\mathbf K=-\widehat r\times\nabla_\Omega u,
   \qquad
   \mathbf A(r)=-a\,S_{r/a}
      (\widehat r'\times\nabla_\Omega' u),
   \qquad \mathbf b_{\rm free}=\nabla\times\mathbf A,

   S_\rho f(\widehat r)=\frac{1}{4\pi}
      \int_{S^2}\frac{f(\widehat r')}
      {|\rho\widehat r-\widehat r'|}\,d\Omega'.

Here the vector integral acts on Cartesian components. Its radial
component vanishes, but its local tangential components must still be
rotated at the target. The source includes the actual regional
gradient, with no truncation of its magnetic continuation. Longitude
integrates analytically into toroidal Legendre kernels; latitude uses
adaptive integration in the cap/closed coordinates. Analytic radial
and angular kernel derivatives give all three magnetic components.
There is no finite-difference curl in this evaluator.
This is the same free-space sheet-current Newton layer used by
``regional_sheet_energy``. Changing its field evaluation changes
neither that physical energy form nor the finite-space evolution.
For the free field, integration by parts gives the explicit connection

.. math::

   \int_{\mathbb R^3}\frac{|\mathbf b_{\rm free}|^2}{\mu_0}\,dV
   =\int_{r=a}\mathbf A\cdot\mathbf K\,dS
   =\frac{a^3}{\mu_0}\int_{S^2}
     (\widehat r\times\nabla_\Omega u)\cdot
     S_1(\widehat r\times\nabla_\Omega u)\,d\Omega.

This is the squared magnetic norm; physical magnetic energy is half
of it. The finite-gap regular image and upper potential retain their
separately derived energy terms.

At exactly the lower sphere, use the one-sided identities

.. math::

   b_r=S_1(-\Delta_\Omega u),\qquad
   \mathbf b_t^+=\frac{-\nabla_\Omega u+\nabla_\Omega S_1u}{2},
   \qquad
   \mathbf b_t^-=\frac{\nabla_\Omega u+\nabla_\Omega S_1u}{2}.

The normal trace retains both distributional footprint line sources.
No point is shifted a small distance above the sphere. The enforced
magnetic jump is a construction identity, **not** an independent
convergence measurement at that boundary. Off-sheet Biot--Savart,
solid-harmonic and spatial-derivative tests supply independent checks.
The singular footprint and polar trace limits are not evaluated by
this diagnostic.

The finite-gap field adds the regular potential

.. math::

   V_{\rm image}(r)=-R\sum_{nm}w_{nm}(r/R)^nY_{nm},\qquad
   w_{nm}=\frac{n}{2n+1}(a/R)^{n+2}u_{nm}-v_{nm}.

Its field is synthesized directly from these coefficients, rather
than subtracting two large copies of the free-field continuation.
Only the lower contribution to this image decays exponentially with
degree at the upper sphere. The upper-potential continuation still
requires its own refinement, especially near its equatorial trace.
The volume-current, junction and grazing-current fields are unchanged.

``prepare_regional_potential_field`` is an explicitly CPU diagnostic
in ``scripts/tools/check_regional_traces.py``. Its prepared source
contracts the regional coordinates with the actual sampled histories,
not a dense matrix of every possible magnetic field. It shares source
integration over bounded target batches and normalizes each history
independently. Adaptive error estimates are retained separately from
field/state error; failure to attain tolerance raises an error instead
of silently moving the point or loosening the requested tolerance.
An off-sheet probe at ``r/a=1+1e-9`` exhausted adaptive precision in
a nonsmooth manufactured case. Thus this evaluator is not a claim of
uniform numerical accuracy arbitrarily close to contact. The exact
surface formula and resolved off-surface measurements remain distinct.

The history driver enables this evaluation only with
``--direct-potential-tolerance``. ``--potential-heights`` compares
the same saved state's direct and SH fields at explicit heights in
metres; this comparison is neither a re-solve nor a Faraday residual.
``--endpoint-indices`` can isolate members of the nine fixed ribbons
for focused quadrature refinement; reports retain their original
indices. Default endpoint checks still include all nine.

The new independent tests check analytic fields of degrees one and
four above, below and exactly on the sheet; all vector components;
small and zero batch columns; compact endpoint embeddings; the
longitude kernel and its derivatives against direct quadrature; a
nonsmooth regional field against two-dimensional Biot--Savart; and
vacuum curl/divergence by independent spatial differences. The
finite-gap replay test checks the complete image and both boundary
laws against a known degree-one potential in both evaluation modes.

Native same-state comparison
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use the unchanged C=192, endpoint-cutoff-2048, base-384 plus five
profile-pair checkpoint from :ref:`gap-independent-endpoint-cutoff`.
At the fixed probes (theta, phi) = (23,17), (61,73), (119,153),
(157,291) degrees, compare the direct field with SH continuation
degree 1536. The following are maximum absolute component differences
over those four points for the **total response**, divided by the
positive startup window. They are mean magnetic changes, in T/s,
not instantaneous rates or Faraday residuals.

.. list-table:: SH field minus direct layer field, unchanged state
   :header-rows: 1

   * - Height above lower sheet
     - 0.001 s window
     - 0.01 s window
     - 0.1 s window
     - 0.5 s window
   * - 0 m, above trace
     - 1.13096e-10
     - 8.37729e-11
     - 1.73690e-11
     - 3.50885e-12
   * - 100 m
     - 1.10450e-10
     - 8.18064e-11
     - 1.69616e-11
     - 3.42654e-12
   * - 1000 m
     - 8.92370e-11
     - 6.60611e-11
     - 1.36993e-11
     - 2.76750e-12
   * - 10000 m
     - 1.05444e-11
     - 7.80037e-12
     - 1.62042e-12
     - 3.27349e-13
   * - 100000 m
     - 6.60200e-21
     - 4.92408e-21
     - 1.10849e-21
     - 3.88310e-22

The 1 ms maximum total-response component at 100 m is 5.38172e-9
T/s; the disagreement above is about 2.05% of that four-probe maximum,
not a local relative error for every component. The total-reference
differences were measured separately: their maxima over all these
heights/windows stay below 4.29e-19 T/s.

Three adaptive tolerances, 1e-8, 1e-9 and 1e-10, give maximum final
increments of 1.59e-22 and 4.12e-23 T/s over the **off-sheet** response
probes/windows. At exactly the sheet, the independently integrated
one-sided formula changes by at most 1.98e-20 and 1.25e-20 T/s.
These are measured quadrature increments, not theoretical bounds.
They are much smaller than the near-sheet continuation discrepancy.
This localizes that discrepancy to the older field representation;
it says nothing by itself about the separate seed Faraday defect.
Additional same-state probes at 10 and 30 m, closer than the finest
ribbon nodes, change by at most 9.97e-21 T/s for the response when
tolerance is tightened from 1e-8 to 1e-10. The reference change is
below 7.29e-30 T/s. These completed reports have suffixes
``-near-potential-1e8.json`` and ``-near-potential-1e10.json`` and
use ``--potential-heights 10 30`` on the same full startup replay.

The tolerance-1e-9 run also checks both magnetic boundary traces.
The lower potential jump agrees by the analytic construction and is
explicitly labeled as enforced. The remaining lower current-field
disagreement stays below 4.75e-16 T/s over these windows. At the upper
sphere the potential and current disagreements stay below 3.84e-20
and 1.86e-16 T/s respectively. None is a full volume-equation check.

The three completed reports use the stem
``/private/tmp/native-direct-endpoint-D2048-B384-P5`` and suffixes
``-direct-potential-1e8.json``, ``-direct-potential-1e9.json`` and
``-direct-potential-1e10.json``. Reproduce each with
``check_mage_gap_history.py`` on the stem's checkpoint and
``--startup-integrals`` replay, using::

   --direct-potential-tolerance TOL
   --potential-heights 0 100 1000 10000 100000

The middle run also uses ``--boundary-traces``. These experiments
retain the native manifest and signed field arrays in their reports.
Large checkpoints still require the durable archive specified in G6;
these temporary paths do not satisfy that requirement.

Focused endpoint-mapping comparison
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Keep the same state and first 1 ms window. Evaluate fixed ribbons
1 and 7 (zero-based): the northern upper-crossing segment at longitude
133 degrees, from colatitude 37.6827803 to 47.8695852 degrees, and
the closed segment at longitude 157 degrees, from 66.3987074 to
113.6012926 degrees. This is a focused test, not all nine ribbons.
Both the reference and response are retained; no common residual is
subtracted. The compared quantity is

.. math::

   \frac{1}{\Delta t}\left(
     \int_{t_0}^{t_0+\Delta t}\mathbf E_{\rm mapped}\,dt
     -\int_{t_0}^{t_0+\Delta t}\mathbf E_{\rm endpoint}\,dt\right).

It uses the complete magnetic change in the ribbon integral. The
mean endpoint fields have vector magnitudes of approximately
3.39e-4 and 3.78e-4 V/m for the response. At ribbon quadrature order
two per panel, replacing the lower SH continuation by the direct
layer changes the response residual norms as follows:

.. list-table:: Endpoint electric mismatch, vector norm in V/m
   :header-rows: 1

   * - Evaluation
     - Upper-crossing segment
     - Closed segment
   * - SH continuation, order 2
     - 1.36556e-7
     - 5.02408e-8
   * - Direct layer, order 2
     - 3.65965e-9
     - 2.37635e-9
   * - Direct layer, order 4
     - 3.65981e-9
     - 2.37896e-9
   * - Direct layer, order 6
     - 3.65981e-9
     - 2.38136e-9

The order-2 to order-4 maximum component changes are 2.24e-12 and
8.24e-12 V/m for the two response ribbons. The reference residual
norms at order four are 7.38154e-12 and 1.19158e-14 V/m; changing
quadrature changes reference components by less than 3.71e-19 V/m.
The order-4 to order-6 maximum response component changes are
5.90e-16 and 8.15e-12 V/m. The closed ribbon's phi-component
increments do **not** show a decreasing trend at these orders;
they remain small in absolute units, but are not an asymptotic
convergence proof. The reference components do not change at the
reported floating-point precision in this final increment.
The final residual norm improvements relative to the old order-two
harmonic evaluation are approximately 37.3 and 21.1 times.
These are diagnostic refinement measurements, not a new state-space
solve or an acceptance result using retrospectively chosen scales.

The reports retain the separate endpoint normal magnetic changes,
surface curls and their residuals. Small endpoint E mismatch alone
does not pass those independent equations, and vector norms must
not conceal a weak component's relative error.
For the order-six check, the independent angular derivative step is
reduced from 1e-4 to 2.5e-5 radians. The two closed endpoints retain
total-response mean normal-Faraday residuals of +6.23497e-14 and
-1.89606e-13 T/s. The respective changes under derivative refinement
are only -3.963e-17 and +2.944e-17 T/s. Their normal magnetic sides
are 1.63334e-11 and 2.06988e-11 T/s: the residuals are roughly
0.38% and 0.91% of the larger local physical side. These local ratios
are explanatory, not replacements for the contract's frozen scales.
Thus the remaining normal defect is not removed by either direct
potential evaluation or this derivative refinement. The total
reference residuals remain below 2.50e-17 T/s at these endpoints.
Both open-segment response normal residuals are below 7.40e-18 T/s.
The finite-state, remaining field, and full-volume checks are still
required; no ordinary curved ``Simulation`` is enabled by this result.

Use the same checkpoint, with the replay's zero and 1 ms columns
only, and ``check_mage_gap_history.py`` options::

   --startup-integrals STARTUP_1MS.npz
   --endpoints --endpoint-indices 1 7
   --theta-intervals 48 --ribbon-order Q
   --direct-potential-tolerance 1e-8

The radial panel boundaries and source order 600 remain those of
the saved assembly. Orders 2, 4 and 6 use 512, 1024 and 1536 active
nodes across the two ribbons; their closest heights above the
lower sheet are 97.61, 32.07 and 15.60 m. Padding nodes with exactly
zero ribbon area are not evaluated. Omitting the last option gives the harmonic
comparison. The two-column replay is a lossless subset: retain
``initial`` and ``source_metadata_json`` unchanged, and select
columns 0:2 in ``states``, ``rates``, ``changes`` and ``integrals``,
and entries 0:2 in ``offsets``. No initial state or forcing is
recomputed. Report suffixes are ``-endpoints-harmonic-q2.json``,
``-endpoints-direct-q2.json`` and ``-endpoints-direct-q4.json`` on
the same native stem above. The fourth completed report is
``-endpoints-direct-q6.json`` and adds
``--derivative-step 2.5e-5``. The order-two/four runs use the default
1e-4 step. All four runs completed.

Verification for this change: 222 targeted NumPy/JAX tests passed.
After avoiding work on exactly zero startup columns, the 17 directly
affected field/replay tests were rerun successfully. After subsequently
preparing the fixed polynomial normalizations once, all 66 regional
trace/layer tests passed again. Ruff checks and formatting pass, as does the strict
Sphinx build. These test counts verify the implementation and stated
identities, not the unresolved complete native reconstruction.

.. _gap-fixed-cutoff-closed-refinement:

More independent closed-line modes at a fixed endpoint cutoff
-------------------------------------------------------------

The next controlled study holds the projected endpoint cutoff at 2048
and increases the retained closed polynomial degree from 384 to 576
and 768. All ten endpoint profiles, both cap spaces (degree 192),
current coordinates, upper potential, input fits and physical loads
are unchanged. The three spaces have 8714, 10058 and 11402 evolved
coordinates. Both equilibria and startup histories are re-solved;
no old trajectory is interpolated. Energy and lower-work quadrature
orders remain 3072 and 3200. The direct potential evaluator is fixed.

These are nested trial spaces, not three differently fitted profile
collections. Expressing each old closed embedding in the next space
leaves maximum coefficient discrepancies of 2.85e-14 and 1.36e-13.
The normalized magnetic-energy Gram matrices on common actual response
states, rates and changes differ by at most 4.21e-14 and 2.54e-14.
The largest scaled algebraic evolution residual remains below 2.24e-11.
None of these algebraic checks substitutes for spatial equations.

The independent spatial comparison keeps the 36 seed-neighborhood
points and now checks normal Faraday at all 18 endpoints of the nine
fixed ribbons. Both total solutions are retained. At positive offset
T the reported rate-equivalent residual is

.. math::

   r_n(T)=\frac{\Delta b_r+
       \operatorname{curl}_S\int_0^T E_t\,dt}{T}.

At T=0.001 seconds, the total-response measurements are:

.. list-table:: Fixed-space-comparison diagnostics
   :header-rows: 1

   * - Retained closed degree
     - Seed maximum (T/s)
     - Seed RMS (T/s)
     - Endpoint maximum (T/s)
     - Mean footprint E_phi jump (V/m)
   * - 384
     - 7.60427e-13
     - 2.38701e-13
     - 2.56238e-13
     - 1.39645e-6
   * - 576
     - 1.81582e-13
     - 5.52652e-14
     - 5.38826e-14
     - 1.51228e-6
   * - 768
     - 1.04851e-13
     - 4.05679e-14
     - 3.14925e-14
     - 1.52903e-6

The seed and endpoint maxima improve by approximately 7.25 and 8.14
times, respectively. Individual points need not improve monotonically:
the original northern closed endpoint changes from +6.23e-14 through
+4.74e-14 to -2.51e-14 T/s. The footprint jump does **not** improve.
It is the maximum over both footprints and the fixed longitude probes,
using the mean electric field over this same interval. Increasing the
ordinary closed space does not independently refine the endpoint-profile
cutoff or prove distributional interface convergence.

At 0.01 seconds the endpoint response maxima are 2.61e-15, 2.33e-15
and 2.33e-15 T/s. At 0.1 and 0.5 seconds they remain approximately
5.30e-16 T/s, dominated by the unchanged upper-boundary part of this
experiment. The total-reference endpoint maxima also remain about
5.30e-16 T/s. These are measured dimensional residuals, not replacement
acceptance scales or a new claim that all boundary equations pass.

The 1 ms response magnetic-change increments have relative energy norms
1.51e-5 and 3.42e-6 in the finer saved metric. This is convergence of
the change, not only of the much larger total magnetic state; it still
does not control its spatial derivatives. The initial right-rate
increments are much larger (about 1.03% and 0.676%). Startup has not
been removed, ramped or smoothed.

Diagnostic and assembly controls
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Tightening the direct potential tolerance from 1e-8 to 1e-10 at the
original two ribbons in the degree-384 state changes the normal
residual by less than 6.94e-21 T/s. For the degree-768 state, increasing
current-source order from 600 to 900 to 1200 changes the response
endpoint residuals by at most 2.04e-18 and 3.11e-18 T/s over the two
increments. The corresponding reference increments are below 2.59e-18
T/s. This refines source integration, not the saved current-field
harmonic table, the radial table, or the current state space.

Halving the diagnostic angular step from 2.5e-5 to 1.25e-5 and
6.25e-6 radians changes the response endpoint residuals by at most
8.39e-18 and 1.78e-17 T/s; reference increments are below 2.01e-17
T/s. These increments are not decreasing, but are small relative to
the remaining early response defect. They do not remove that defect
or establish a uniformly accurate derivative at an interface.

Independent energy quadrature on 19 actual fields from the degree-576
history gives normalized Gram increments of 6.24e-5 and 2.12e-5 for
orders 3072, 4096 and 5120. This is not a bound on all directions of
the assembled operator or a re-solve with the finer metric.

A separate degree-768 re-solve raises only energy quadrature from
3072 to 4096, retaining offsets 0, 0.001 and 0.01 seconds. Both
potential continuations, the forcing and all eight boundary-work
blocks are bit-for-bit identical; source checksums are identical.
The response magnetic-change difference has relative energy norm
2.47e-8 at 1 ms and 2.26e-8 at 0.01 s. The initial right-rate
difference is larger, about 0.139%. The 1 ms mean footprint jump
changes from 1.52903e-6 to 1.41101e-6 V/m, about 7.7%.
Thus the interface diagnostic also remains sensitive to energy
integration, despite the small change in the bulk magnetic history.
It cannot be declared converged from the state-space comparison.
The independently audited 1 ms seed maximum becomes 1.06848e-13 T/s
(previously 1.04851e-13); the endpoint maximum becomes 3.24463e-14
T/s (previously 3.14925e-14). Maximum changes at individual response
probes are 2.26e-15 and 9.54e-16 T/s respectively. These are much
smaller than the changes from enlarging the closed space, but not
zero. At 0.01 s the new maxima are 6.29e-15 and 2.43e-15 T/s.
This single re-solved energy refinement is a sensitivity check, not
a completed multi-level convergence bound for the evolved solution.

Reproduction and interpretation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use the same parent as :ref:`gap-independent-endpoint-cutoff` and
``check_mage_resolution.py`` with::

   --degrees 2048 --cap-degree 192 --energy-order 3072 --work-order 3200
   --endpoint-base-degree B --profile-pairs 5
   --startup-offsets 0 .001 .01 .1 .5
   --prefix /private/tmp/native-closed-refine-D2048-BB-P5

Here B is 576 or 768; the degree-384 files retain their earlier
``native-direct-endpoint-D2048-B384-P5`` stem. All three have completed
``-normals.json`` reports under the ``native-closed-refine`` stem, from
``check_mage_gap_history.py`` with the matching checkpoint and replay::

   --endpoint-normals --direct-potential-tolerance 1e-8
   --seed-normal-tolerance 1e-8
   --seed-offsets -.08 -.06 -.04 -.02 0 .02 .04 .06 .08
   --derivative-step 2.5e-5

The new normal-only option uses the same physical fields and endpoint
locations as the full ribbon audit, without integrating the ribbons.
Its manufactured-history regression checks equality with that audit
and forbids ribbon construction. Completion of these reports therefore
means completion of the requested normal/interface checks, **not** a
new nine-ribbon electric-mapping or full-volume validation. The source
quadrature checks use lossless zero/1 ms replay subsets and suffixes
``-normals-q900.json`` and ``-normals-q1200.json``. The tighter baseline
check uses endpoint indices 1 and 7 and suffix ``-normals-tight.json``.
The finer angular-step checks use all nine endpoint pairs, the same
zero/1 ms subset, and suffixes ``-normals-h125.json`` and
``-normals-h625.json``. None of these checks changes the solved state.
The energy-only re-solve has stem
``native-closed-refine-D2048-B768-P5-E4096``. Use the same assembly
command with ``--energy-order 4096`` and startup offsets ``0 .001 .01``.
Its ``-normals.json`` checks all endpoint pairs with the direct layer;
its separate ``-seeds.json`` uses the same 36 seed offsets and Newton
tolerance without a ribbon or off-surface check. Both reports completed.
The independent degree-576 energy-Gram comparison is ``-energy.json``
on its original stem, generated by ``check_mage_energy.py`` with
orders ``3072 4096 5120`` and all five saved startup offsets.

This study gives controlled evidence for a remaining finite-state
contribution to the early off-interface defect. It also isolates an
interface limitation that is not cured by this particular refinement.
It introduces no residual fit, new profile, physical damping or changed
boundary condition. It does not establish complete reconstruction or
enable the ordinary curved ``Simulation``.

Verification: 79 targeted NumPy/JAX tests pass, including the focused
normal-only path and regional basis/layer identities. Ruff checks and
formatting pass. The strict Sphinx build passes. These checks validate
the diagnostic implementation, not the outstanding physical gates.

.. _gap-joint-endpoint-energy-refinement:

Independent endpoint-cutoff and integration refinement
-------------------------------------------------------

The next study keeps 768 ordinary closed degrees, all ten endpoint
profiles, degree-192 caps and 11402 evolved coordinates. The current
space, magnetic tables, upper potential, native incoming data and both
physical loads remain those of :ref:`gap-fixed-cutoff-closed-refinement`.
Offsets are 0, 0.001 and 0.01 seconds. Every changed assembly is
re-solved, including its reference equilibrium; no old trajectory is
interpolated. The two independent controls are the finite-polynomial
endpoint cutoff and quadrature of the physical forms.

The evolution remains the same weak spectral/regional Galerkin system
with analytic basis derivatives and exact affine exponential startup
integration. Finite differences appear only in the independent spatial
curl diagnostic. The direct Newton layer evaluates the same magnetic
potential without an additional harmonic continuation cutoff; it is
not a new evolution equation or a correction to Faraday's law.

At fixed cutoff 2048, energy orders 3072, 4096 and 5120 give the
following maxima over the same footprint/longitude probes. The reported
electric field is the time integral divided by its positive duration.

.. list-table:: Energy-only refinement of the total-response footprint jump
   :header-rows: 1

   * - Energy order
     - 1 ms mean jump (V/m)
     - 10 ms mean jump (V/m)
   * - 3072
     - 1.52903e-6
     - 1.52335e-7
   * - 4096
     - 1.41101e-6
     - 1.40446e-7
   * - 5120
     - 1.35686e-6
     - 1.34974e-7

The successive 1 ms changes are 1.18018e-7 and 5.41519e-8 V/m.
They decrease, but the last is still about 3.8% of the previous jump.
This percentage describes sensitivity of this diagnostic, not the
contract's independently fixed physical error budget. Over those same
increments the response magnetic-change differences have relative
energy norms 2.47e-8 and 1.99e-8 at 1 ms, in the finer saved metric.
The initial right-rate differences are about 0.139% and 0.0541%.
Thus a stable bulk magnetic history does not establish an accurate
interface trace or initial derivative.

The order-5120 run reuses the order-4096 work forms. Both potential
continuations, forcing and all eight boundary-work blocks are verified
bit-identical; source hashes match. Only lower-potential energy is
reintegrated. The driver implements this through the existing
``--reuse-assembly`` option when ``--energy-order`` changes. A small
physical regression compares it with a fully fresh finer assembly,
including both startup histories, and forbids rebuilding boundary work
on the reuse path. This saves calculation without changing a load,
regularizing a solve or modifying any physical bilinear form.

Holding energy order 5120 and lower-work order 3200 fixed, endpoint
cutoffs 2048, 3072 and 4096 give:

.. list-table:: Endpoint-cutoff refinement of the total-response footprint jump
   :header-rows: 1

   * - Endpoint cutoff
     - 1 ms mean jump (V/m)
     - 10 ms mean jump (V/m)
   * - 2048
     - 1.35686e-6
     - 1.34974e-7
   * - 3072
     - 6.46641e-7
     - 6.38684e-8
   * - 4096
     - 4.03465e-7
     - 4.01140e-8

The 1 ms maximum decreases by about 3.36 times. The reference maxima
remain below 1.60e-9 V/m; both totals and their correction are stored,
not only a difference in which common errors could cancel. All ten
endpoint profiles remain independent coordinates. Their normalized
pre-QR tail condition numbers decrease from about 7990 through 3224
to 2179, without rank truncation. The profile coordinates themselves
change under QR as the cutoff changes: raw coefficient differences
are not magnetic-field errors.

No initial interval has been omitted. The instantaneous response
electric jump at the switch remains approximately 4.48e-4 V/m at
all three cutoffs, while the magnetic state and its initial zero
change remain continuous. The table measures the subsequent integral
including that initial layer, not a claim that the incompatible
classical initial derivative has disappeared. Numerical millisecond
tests of the reduced equations do not establish their physical
applicability on a millisecond propagation timescale.

Independent normal-Faraday checks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each cutoff is checked at the unchanged 36 seed-neighborhood points
and all 18 endpoints, using the direct Newton normal trace and an
independent angular derivative step of 2.5e-5 radians. These are
normal-only endpoint checks, not a new electric-mapping or volume
audit. At 1 ms the total-response rate-equivalent residuals are:

.. list-table:: Same-probe normal-Faraday residuals, T/s
   :header-rows: 1

   * - Endpoint cutoff
     - Seed maximum
     - Seed RMS
     - Endpoint maximum
     - Endpoint RMS
   * - 2048
     - 1.07942e-13
     - 4.15857e-14
     - 3.27065e-14
     - 1.59391e-14
   * - 3072
     - 7.89408e-14
     - 3.05626e-14
     - 2.78989e-14
     - 9.92137e-15
   * - 4096
     - 6.80610e-14
     - 2.46712e-14
     - 1.99962e-14
     - 7.04820e-15

The seed and endpoint maxima improve by about 1.59 and 1.64 times.
The worst endpoint moves between the first two spaces; individual
points need not improve monotonically. At 10 ms, the seed maxima
are 6.46568e-15, 2.43445e-15 and 1.39812e-15 T/s; the endpoint
maxima are 2.46678e-15, 5.74773e-16 and 5.30144e-16 T/s.
Reference seed maxima stay below 9.06e-17 T/s, while reference
endpoint maxima remain about 5.30e-16 T/s. The unchanged upper part
still limits some measurements. These dimensional comparisons do
not replace the contract's frozen scales or its uncertainty checks.

At cutoff 4096 a separate combined integration control raises energy
order from 5120 to 6144 and lower-work order from 3200 to 5120.
The projection arrays and forcing are verified bit-identical, with
the same source hashes. Its mean response footprint jumps are
3.62092e-7 and 3.68493e-8 V/m at 1 and 10 ms. The respective changes
are 4.13730e-8 and 3.26466e-9 V/m, approximately 10.3% and 8.1% of
the preceding values. The reference jump remains below 2.96e-9 V/m.
This is a combined quadrature-sensitivity measurement; it does not
attribute the difference separately to energy and work, or provide
two final increments for either at the finest cutoff. The improvement
with endpoint resolution survives this control, but does not establish
a zero limiting jump or complete interface acceptance.

In the finer saved metric, the combined control changes the response
magnetic increment by relative energy norms 2.97e-8 and 2.68e-8 at
1 and 10 ms. Its initial right-rate change is about 0.122%.
This again separates bulk magnetic convergence from interface
accuracy. Across these four new solves the largest scaled algebraic
evolution residual is below 3.40e-11. Small algebraic residuals do not
bound the independent spatial-equation errors.

The finer integration changes the 1 ms response endpoint maximum
from 1.99962e-14 to 2.01153e-14 T/s, with a largest pointwise change
of 1.90e-16 T/s over all 18 endpoints. At 10 ms the maximum remains
about 5.30e-16 T/s, although individual response probes change by
up to 1.92e-16 T/s. Reference probe changes reach 1.19e-16 T/s;
their maximum also remains about 5.30e-16 T/s. These small absolute
changes do not eliminate the larger early response defect, and
must not be described as small relative errors in every weak
component or near-zero residual.

The same control changes the 1 ms response seed maximum from
6.80610e-14 to 6.84651e-14 T/s, and its RMS from 2.46712e-14 to
2.48317e-14 T/s. The largest pointwise increment is 4.37e-16 T/s.
At 10 ms the new maximum is 1.35458e-15 T/s and the largest
increment is 1.53e-16 T/s. Reference seed maxima remain below
1.06e-16 T/s, with increments below 9.29e-17 T/s. Thus better
integration does not remove the larger early seed defect either.
The largest sum of the finer seed evaluator's three regional
adaptive error estimates is about 1.05e-15 T/s. Those estimates
concern batched quadrature norms, not rigorous per-point uncertainty
bounds or the contract's required two-refinement uncertainty budget.

Reproduction and limits
~~~~~~~~~~~~~~~~~~~~~~~~

Use ``check_mage_resolution.py`` with parent
``/private/tmp/native-joint-C192-D1024-B12288-D1024-assembly.npz``::

   --degrees 2048 --cap-degree 192 --energy-order 5120 --work-order 3200
   --endpoint-base-degree 768 --profile-pairs 5
   --startup-offsets 0 .001 .01
   --prefix /private/tmp/native-interface-D2048-B768-E5120

Repeat with ``--degrees 3072`` and ``--degrees 4096``, changing the
corresponding D2048 part of the output stem.
The 2048 energy-only run additionally uses
``--reuse-assembly
/private/tmp/native-closed-refine-D2048-B768-P5-E4096-matrices.npz``.
The combined control uses D=4096, ``--energy-order 6144
--work-order 5120`` and stem
``native-interface-D4096-B768-E6144-W5120``. Source SHA-256 hashes
are retained in every assembly and replay; the common values are::

   parent: a7dcab5abb1435de331614664b024d0386e9af3b6a9a90516116840b7e338cac
   inner boundary: 1726a7327ecf01d838a5dc5afb29345fd3d3ec7b2bf6e47f2a6bcff271b17875
   outer boundary: bfa931fff90cb82a66b106e28ae4c352c021fea3e5e20ffb4b506cebd64c7375

Run ``check_mage_gap_history.py`` on the matching ``-checkpoint.npz``
and ``--startup-integrals ...-startup.npz``. All normal checks use
``--derivative-step 2.5e-5``. For cutoffs 2048 and 3072, the
``-normals.json`` report combines::

   --endpoint-normals --direct-potential-tolerance 1e-8
   --seed-normal-tolerance 1e-8
   --seed-offsets -.08 -.06 -.04 -.02 0 .02 .04 .06 .08

For both cutoff-4096 solves, ``-normals.json`` uses the first line
only; ``-seeds.json`` uses the last two lines only. Their separation
permits concurrent diagnostics without changing the measurements.
The ``-rates.json`` reports instead use ``--startup-rates`` with
no optional spatial checks, retaining instantaneous analytic jumps
including the initial right limit. No interpolation or time
differencing enters either startup mode.

All ten reports listed above completed, retaining both totals,
their analytic footprint correction and the zero startup window.
Completion refers only to each report's explicit requested checks;
none of these reports requests a new ribbon-mapping or volume audit.

These results support separate finite-state, endpoint-representation
and integration contributions to the observed defects. They neither
require a change to the chosen boundary law nor prove that every
remaining discrepancy is only numerical. The complete weak gap
reconstruction, the full native time/measurement coverage and a
durable replay archive remain separate requirements. The ordinary
curved ``Simulation`` remains disabled. The refinement study does
not add smoothing, a fitted correction, new endpoint profiles,
physical damping or extra state variables.

Implementation verification for this round: 79 targeted history,
regional-trace and direct-layer tests passed, followed by 22 analytic
initial-layer tests, covering NumPy and JAX where applicable. Ruff
checks and formatting pass, as does the strict Sphinx build. The
symbolic suite could not be executed because its declared test
dependency SymPy is absent from the local environment; it is not
counted as reverified. These checks do not change the open native
acceptance gates.
