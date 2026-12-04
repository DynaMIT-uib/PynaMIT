Cause investigation: separate the equations from their tests
============================================================

Goal: locate the steady IGRF ribbon mismatch, distinguishing missing
approximation directions, numerical equation error, and incompatibility
of the selected boundary/interface formulation. Full model acceptance
remains incomplete. Completed runs and their source snapshots are
preserved unchanged. The current evidence below supersedes the older
status statements in the dated development record that follows.

Causal conclusion and remaining scope
-------------------------------------

The steady discrepancy is no longer an unidentified failure. The
controlled evidence distinguishes three contributions:

* **Numerical defects and conditioning:** the earlier upper source
  integration failed an analytic physical-field test on the actual
  charts; nearly cancelling potential/current coordinates also produced
  misleading work residuals. Geometry-conforming source rules, consistent
  source adjoints, joined scalar spaces and orthogonal current coordinates
  repair these independently tested defects without changing the loads.
* **Spatial restrictions:** the old geographic-longitude polar envelope
  excluded otherwise smooth physical current profiles. The angle-space
  comparison removes that restriction at unchanged state count. Separate
  current and scalar refinements were necessary; neither alone controlled
  the complete boundary problem.
* **The remaining microvolt ribbons:** direct moment-to-voltage
  reconstruction now locates their dominant content in omitted meridional
  current degrees, on both closed and cap lines. Their spectral peaks move
  with the truncation. Retained-equation, source-inverse, observer and
  geometry errors have separate measured controls below. No extra
  induction term or changed boundary law was needed for this attribution.

This establishes the cause of the observed steady mismatch within the
stated finite-geometry experiment. It is not a proof of global continuum
well-posedness or exact limiting interface traces. A full magnetic volume
reconstruction, dynamic Faraday check and complete energy balance on a
matching corrected trajectory are still required for full model acceptance.
The finite-offset interface checks expose no persistent tangential-electric
jump, but do not remove that qualification. The ideality and inertia-free
assumptions, local upper impedance, fixed conductances and fixed geometry
remain explicit model assumptions, not quantities validated by a small
steady residual.

The preceding verification runs pass 77 current-coordinate/geometry/source
tests and 238 loaded-gap/complete-work/scalar/source/projection tests.
Their JUnit records are ``moment-ribbon-controls-20261116.xml`` and
``steady-cause-physics-regressions-20261116.xml``. The subsequent
volume/current-energy changes pass 220 focused tests, recorded in
``stable-current-reconstruction-regressions-20261116.xml``; the newest
58-test current-basis run includes the corrected nested-space observer
and is recorded in ``nested-current-attribution-regressions-20261116.xml``.
The latter runs overlap and must not be added as distinct test counts.

Targeted current-space re-solve (16 November)
--------------------------------------------

The current state is ``joined-angle-tail-p64-cap56-20261116``, SHA-256
``1a56712d29f197256847172819c6f060bd6109a803d35085bc5727ca68e31bc6``.
Closed/cap meridional degrees 64/56 replace 56/48; every current,
independent sheet and both boundary scalars are re-solved. Geometry,
longitude, source/scalar spaces and physical laws stay unchanged.
The 21,621-current solve takes 838 seconds and 19 actions, with fresh
relative work ``1.00315e-10`` for its predeclared ``1e-10`` target.
It and its automatic observations have completed.

All thirty fixed physical ribbons improve: maximum/RMS defect
3.13665/1.37184 becomes 0.712424/0.299284 microvolts. Cap/closed
whole-domain CF mismatch RMS becomes 0.310411/0.0341055 microvolts,
from 1.19426/0.0616292. The lower surface-loop maximum worsens from
0.00904374 to 0.0117451 microvolts. Integrated-current patch checks
remain close; finite-offset interfaces approach the required electric
and current transmission conditions without proving exact traces.
Path quadrature 12/24 changes the ribbons by at most ``2.41e-12 V``.
The signed comparison and evidence hashes are in
``targeted-current-refinement-comparison-20261116.json``.

Independent retracing has a comparable effect to some of these smaller
residuals. At longitude 4.6 the closed ribbon changes from +0.0426 to
-0.1794 microvolts and cap leg zero from +0.6326 to +0.1877 microvolts.
The worst original cap ribbon remains about -0.7005 microvolts. These
hold the physical fields fixed, separate position/tangent changes, and
are not a re-solve with changed geometry. They must remain in the
uncertainty assessment.

The moment partition required an observer correction: the grazing
function is orthogonalized against all retained bounded polynomials,
so it changes under enrichment. Raw coefficient-index slices do not
identify the physical retained subspace. The corrected observer uses
overlap projections onto that smaller space, with the next five
directions defined by the difference of nested projectors. Independent
manufactured tests verify retention of the grazing function and
orthogonality/completeness of the pieces. The solved fields and full
reconstructed voltage arrays are unchanged.

The corrected first-five-direction increment reproduces the twenty
cap ribbons to RMS/maximum 0.0259471/0.0549613 microvolts for 56/48
and 0.0185246/0.0289065 for 64/56. Thus the truncation explanation
survives this correction. Earlier statements assigning over 99.9
percent of a coordinate-index norm to omitted physical directions,
and the old retained/omitted numerical partition below, are superseded
by ``balanced-angle-nested-moment-ribbons-20261116.json`` and
``tail-angle-nested-moment-ribbons-20261116.json``. They must not be
interpreted as energy-error estimates.

The new state's volume FAC/sheet controls use its stable basis without
conversion to legacy polynomial coordinates. At observer degrees 12/24,
source orders 80/112 change interior current moments by less than
``2e-14`` relatively; boundary-flux moments by at most ``1.65e-9``.
Independent finite-difference tests of
``r*djr/dr + 2*jr = l*(l+1)*jcf`` reach relative defects below
``5.3e-12`` at the finer steps on the three sampled radii. The
degree-24 outer probe improves by about sixteen when its step halves,
as expected for the fourth-order stencil. These confirm resolved
current moments, not complete magnetic reconstruction or energy.
The reports are ``joined-angle-tail-volume-continuity-20261116`` and
``joined-angle-tail-volume-continuity-l24-20261116``.

The subsequent ``coupled_magnetic_check.py`` uses those same current
coordinates and the saved boundary scalars. Lower chi is the total
magnetic-potential jump; upper U is the total tangential magnetic
potential minus the particular current field's upper trace. The
independent prescribed-field tests verify these signs, both boundary
traces, Ampere's law and the complete potential/current energy pairing.
The 225-test current/toroidal/spectral suite passes, recorded in
``matching-magnetic-regressions-20261116.xml``.

Three same-state observations (harmonic degree/radial order 12/24,
12/48 and 24/48) separate approximation errors. In the 24/48 case:

* scalar-value versus gradient moments differ by at most ``1.13e-14``
  relatively, and boundary-current moments by ``1.96e-10``;
* three interior Ampere residuals are
  ``5.38e-8``, ``2.97e-8``, ``3.81e-7`` relative to the direct current
  norm; independent radial source-interpolation errors account for
  these small discrepancies;
* solenoidal residuals are below ``4.0e-13`` on the same normalization;
* direct gap-plus-ball magnetic energy agrees with Green's formula,
  retaining the current/current, potential/potential and both cross
  pairings. This is NOT a boundary-work or dynamic energy check.

At degree 12, radial refinement changes the energy by ``1.87e-8``
relatively and the sampled fields by at most ``5.11e-8``. Extending
to degree 24 preserves the shared magnetic modes within ``1.62e-15``
but adds 1.68 percent of the resulting energy. This measures added
harmonic content, not an upper bound on the still-unresolved tail.
The full records and source archive are
``matching-magnetic-comparison-20261116.json`` and
``matching-magnetic-sources-20261116.tar.gz``.

Two cached-source interpolation controls were not adopted. Supplying
current-continuity derivative data through global Hermite interpolation
does not uniformly improve the independent current observations.
Subtracting and exactly restoring the analytically known leading
grazing logarithm helps the coarser interpolation but not every finer
derivative. The unchanged sampled currents and reported errors, not
the attractive form of a proposed interpolation, decide its usefulness.
The diagnostic reports retain both favourable and unfavourable cases.

One exact performance repair was adopted: ``hodge_fields`` contracts
meridional spline coefficients before longitude phases and reuses
repeated latitudes. Bounded batches avoid large point-by-mode arrays.
The archived evaluator agrees to ``1.6e-15`` relatively; measured
batch speedups are 49--153, not a whole-run claim. Arbitrary unsorted
paths, both chart systems, multiple fields and block boundaries are
tested. All 113 current/Hodge/boundary tests pass, recorded in
``factorized-magnetic-observer-regressions-20261116.xml``. The old
source and original state are preserved; only this observer routine
differs in the old steady source manifest. The first slow magnetic
observation was stopped before it produced a result and rerun with
the tested factorization. All three completed magnetic observations
record the new source hash.

Full magnetic reconstruction, complete energy and dynamics still
require the same corrected state. A dense full-state Gram would need
about 319 GiB, before constraints, so the next stage must use
contracted diagnostic fields and structured actions. The free scalars
eliminated for steady equilibrium must not be eliminated that way
during evolution. The full goal and visualization stage are recorded
in :ref:`igrf-validation-plan`.

Same-count cap-space comparison and physical interfaces (16 November)
--------------------------------------------------------------------

``joined-angle-current-p48-cap40-20261116`` and its ``-checks`` and
``-voltage`` observations are complete. The cap numerators now have
the form ``sin(a)*cos(a)**k*P(2*a/pi)``, with ``k=0`` for the constant
longitude phase and ``k=1`` for every nonzero geographic Fourier
phase. This removes the analytically identified polar restriction
and permits both polar parities. It is an explicit spatial-space
change, not merely a reparameterization of the old finite space.
The default ``sine`` option preserves archived comparisons exactly.

Both current spaces retain the same grazing residues, physical
transmission lifting, independent sheets and net-current constraint.
``CurrentBasis.project`` embeds nested same-coordinate spaces exactly
to roundoff; a coordinate change instead projects bounded cap
numerators while preserving residues and sheets. The independently
measured initial cap projection errors are 0.00656/0.00409 percent.
They are seed-transfer errors, not errors assigned to the converged
state. The solve meets its ``1e-10`` target in 42 actions and 784 s.
Its state SHA-256 is
``0fb37f4a0abbf236e335bfcc4921d0f829736b7fcc9f05c6ce44030476cee333``.

.. list-table:: Same-count comparison, microvolts
   :header-rows: 1

   * - Quantity
     - Sine space 48/40
     - Angle space 48/40
   * - Whole-domain cap CF RMS
     - 4.15218
     - 2.99335
   * - Largest sampled cap CF mismatch
     - 91.2079
     - 11.4509
   * - Whole-domain closed CF RMS
     - 0.121098
     - 0.122790
   * - Maximum of thirty physical ribbons
     - 1.15681
     - 1.13250
   * - RMS of thirty physical ribbons
     - 0.463728
     - 0.537933
   * - Maximum lower surface loop
     - 0.0100804
     - 0.00252125

The cap CF maxima are now in the interior (angles 0.444 and 0.815),
not near the pole. Global Gauss orders 4/8 agree in RMS within
``1.6e-15 V``. The physical ribbon quadrature changes by at most
``2.24e-12 V``; only twelve of thirty ribbons improve. Thus the
polar correction has a demonstrable effect but has **not removed
the original ribbon residual**. The observed relative electric Hodge
reconstruction errors are ``1.14e-10`` and ``1.61e-10`` on the two
quadrature grids. On the six split ribbons, the remaining voltage is
predominantly CF endpoint mismatch, not a large rotational electric
contribution. Hodge and independent physical observations must still
be distinguished.

``coupled_interface_check.py`` observes the actual load fields and
signed sheet-current balance on both sides of each separating curve.
It records physical distances and signed arrays, not extrapolated
traces. Equal angle offsets have different physical distances on the
two sides; lower distances scale quadratically in angle. The lower
tangential-E differences decrease approximately fourfold as angle
halves, and upper differences approximately twofold. Current-balance
contrasts also decrease, retaining the integrated singular bulk-current
contribution between the displaced points. A finite-offset contrast is
not itself an interface violation. Changing from the sine to angle
state changes these electric contrasts by at most ``1.63e-11 V/m``.
No persistent electric jump is exposed by these observations, but this
does not prove exact distributional traces or volume Faraday.

The analytic interface test prescribes Cartesian potential fields and
independent lower/upper current jumps. Together with the 174 source,
current, scalar and physical-work tests, it passes. The executable
run recipe, full signed ribbon comparison and interface comparison are
``angle-current-comparison-recipe-20261116.json``,
``angle-current-boundary-comparison-20261116.json`` and
``coupled-interface-comparison-20261116.json``. Source snapshots are
``angle-current-sources-20261116.tar.gz`` (SHA-256
``026327725d2e419ad185eed86be7ff673e3211ddb8c9de787ffee0f654d6669f``)
and ``coupled-interface-observer-sources-20261116.tar.gz`` (SHA-256
``26675d7618dd64995d295bc9455ccb0dd23225f5b89fb55232dd6a88f26367b2``).
The individual steady, dynamic, volume and complete-energy acceptance
claims remain separate; full model acceptance is still incomplete.

The subsequent ``-current-work`` observation holds this state fixed
and tests 18,781 current directions, compared with the retained 13,797.
Its largest cap CF moments occur at numerator index 42 (retained
indices end at 40), at longitude orders 17 and 18 (already retained).
The cap CF moment norms increase from ``8.61e-16``/``5.85e-16`` to
``1.93e-14``/``1.24e-14`` in the declared audit source units. Added
sheet-longitude tests change their corresponding norms little. These
are weighted equation moments, **not voltages or energy errors**; their
sizes depend on the explicitly normalized current tests.

``angle-cap-moment-control-20261116.json`` independently integrates
``beta*F_grazing*(Phi_M-Phi_I)`` on both caps, including the common
current-balance anchor, without calling the boundary work operator.
The resulting CF vectors agree with the extended work moments to
0.00226/0.00354 percent in norm. The two dominant individual moments
agree to about ``1e-9`` relative. Gauss orders 4/8/12 agree far more
closely than the moment magnitudes. Thus those omitted meridional
tests expose a genuine unresolved spatial component, not a failed
work-map integration. This does not attribute every physical ribbon
residual to that component or remove the measured geometry uncertainty.
The report embeds the complete executable calculation and input hashes.

A coordinated follow-up, ``joined-angle-balanced-p56-cap48-20261116``,
has completed its solve, physical paths, whole-domain voltage and
interface observations. Closed/cap
degrees and longitude orders, logarithmic longitude order and both
free-scalar longitude spaces increase together. Source longitude and
quadrature are increased too; the same refined geometry and meridional
spline intervals are retained. The solve requests ``1e-11`` and starts
from the exact nested angle-space projection. The pipeline then runs
the same physical paths, whole-domain electric observations and
interface approach checks automatically. The complete settings and
source archive are in ``balanced-angle-comparison-recipe-20261116.json``.
No dynamic or full magnetic-energy acceptance follows automatically.

The 18,781-coordinate solve reaches its cycle limit with residual
``1.85521588399e-11``, above the requested ``1e-11``; its state hash is
``af12f70eebf3121719aa5867f26a852ad1a6c4a02d1ed47c7bf261752d15df97``.
The thirty ribbon maximum/RMS worsens to 3.13665/1.37184 microvolts.
Lower and upper surface-loop maxima are 0.00904374 and 0.0000587436
microvolts. These results do not demonstrate monotone convergence.
``balanced-angle-iteration-ribbons-20261116.json`` independently
observes the first two completed iteration checkpoints: their ribbon
RMS values are 1.37968/1.37882 microvolts and their largest signed
change is 0.007722 microvolts. The main deterioration is therefore
not explained by the final small iteration-residual plateau.

In the observers' declared physical path-voltage normalization, the
largest ribbon defect instead decreases from ``1.40315e-7`` to
``8.64764e-8``. Normalized RMS is nearly unchanged, ``4.57651e-8``
versus ``4.64346e-8``. The voltages being compared are typically
volts to tens of volts; the absolute mismatch is microvolts. Both
absolute and normalized results matter: this is not a large physical
discrepancy, and exact-zero residual is not a sensible acceptance
criterion. These observations do not supply a global error bound or
replace matching dynamic, volume and full-energy checks.

The full endpoint observation gives cap CF RMS 1.194256 microvolts
and closed RMS 0.0616292 microvolts, compared with 2.993349 and
0.122790 previously. Sampled cap maxima fall from 11.4509 to
4.45733 microvolts. Global Gauss-order 4/8 RMS changes are below
``9e-15 V``; sampled Hodge reconstruction errors are ``1.56e-11``
and ``2.20e-11`` relative on the two boundaries. The physical ribbons
still primarily measure CF endpoint mismatch. Thus global potential
compatibility improves while the selected paths worsen; neither
observation can be substituted for the other.

``balanced-angle-observation-comparison-20261116.json`` compares
independent ``beta*F_grazing*(Phi_M-Phi_I)`` integrals on one frozen
56/48 current test space. Cap CF moment norms fall from
``1.9343e-14``/``1.2351e-14`` to ``2.3974e-16``/``1.6282e-16``.
The former peak moments at numerator index 42 change from
``6.0258e-15``/``4.7608e-15`` to ``-2.0986e-20``/``-8.3338e-21``.
Gauss-order 4/8 differences stay below ``1.42e-22``. These are declared
source-weighted moment units, not voltages. This independently verifies
removal of the identified omitted directions, but not of every spatial
error or the entire ribbon discrepancy. No source/work adjoint is called
in this comparison.

The stronger degree-64 common-test control is
``balanced-angle-extended-current-tests-20261116.json``. The cap
moment norms decrease from ``1.93428e-14``/``1.23508e-14`` to
``7.58659e-15``/``4.92747e-15``. Their peaks move from degree 42
to 50 as the retained degree moves from 40 to 48. In both states
more than 99.9 percent of the squared moment norm lies in the first
five higher coefficient indices. These indices were originally
identified with omitted physical directions; the nested-projector
correction above supersedes that interpretation. Longitude orders
17/18, where the peaks occur,
are already retained. Gauss 4/8 differences remain below ``1.42e-22``.
This distinguishes a shrinking residual that follows the truncation
from a fixed, unexplained failed equation. Moment norms themselves
still do not quantify physical ribbon errors.

``current_voltage_spectrum.py`` supplies that missing connection.
Write ``delta=Phi_upper-Phi_lower`` and let ``F`` be the conserved
grazing flux density. The direct moments expand ``F*(delta-c)`` in
orthonormal current polynomials and Fourier phases. One common gauge
``c`` is set by the same bounded current-balance anchor; no separate
cap gauge is removed. Dividing the expansion by ``F`` at the declared
off-interface endpoints gives the predicted ribbon contribution.
No matrix action, source adjoint, changed field or fitted load enters
this observation. Analytic tests verify the Fourier phase order,
potential direction, radial/Fourier normalization and common gauge.

The original index-sliced twenty-cap-ribbon comparison is preserved in
``angle-current-moment-ribbon-reconstruction-20261116.json`` and
``balanced-angle-moment-ribbon-reconstruction-20261116.json``.
The following partition is historical and superseded by the
physical-space projections reported above; the direct ribbons and
complete observer arrays are unchanged:

.. list-table:: Historical index-sliced partition (superseded)
   :header-rows: 1

   * - Retained cap degree
     - Direct ribbon RMS (microvolts)
     - Unexplained RMS (microvolts)
     - Unexplained maximum (microvolts)
   * - 40
     - 0.637440
     - 0.0901694
     - 0.171719
   * - 48
     - 1.677656
     - 0.0226002
     - 0.0554462

In the 56/48 state, the worst signed ribbon is -3.136654 microvolts;
degrees 49--53 alone give -3.137385 microvolts. With the complete
degree-64 observer, the retained-mode contribution is at most
0.000845 microvolts, and omitted longitude modes at most 0.000573
microvolts. Its total prediction differs from the direct ribbons by
0.002990 microvolts RMS and 0.009563 microvolts maximum. Raising
the observer degree to 80 changes the higher-mode remainder and does
not monotonically improve its small reconstruction error; the dominant
five-degree contribution is unchanged. Gauss 4/8 agreement is much
closer. The physical-minus-Hodge CF remainder is at most 0.001445
microvolts. Thus the dominant sampled cap mismatch is attributable
to the omitted meridional current directions, not just correlated
with a separate work diagnostic. This decomposition removes no error
from the actual solution and is not a new convergence trajectory.

The closed-line counterparts,
``angle-current-closed-moment-ribbons-20261116.json`` and
``balanced-angle-closed-moment-ribbons-20261116.json``, retain the
same two-hemisphere potential gauge. With ``x=2*sin(a)^2-1``, the
regular current tests expand
``F*(Phi_1-Phi_0)/(dx/da)`` in normalized Legendre polynomials.
The coordinate Jacobian is restored before observing the endpoint
voltage; an independently specified polynomial with nonconstant flux
verifies the projection to ``3.00e-14`` in its test units.

Retaining degree 48/56 moves the peak omitted degree from 49 to 57.
For the 56/48 state, the degree-80 observation reproduces all ten
closed-ribbon defects to 0.0006464 microvolts RMS and 0.0011071
microvolts maximum. The direct maximum is 0.188773 microvolts.
Degrees 57--61 supply up to 0.175182 microvolts; higher meridional
degrees supply up to 0.013288 microvolts. Retained modes and omitted
longitude modes supply at most 0.000290/0.000115 microvolts. The
degree-96 observer slightly worsens the small remainder, to 0.002912
microvolts maximum. This is an observation-resolution uncertainty,
not a new solution. Both reports preserve their executed source and
input hashes. The dominant closed and cap defects therefore both
live outside their retained meridional current tests.

``balanced-angle-lower-source-k384-20261116.json`` doubles only
the lower current-source inverse intervals from 192 to 384, retaining
degree seven, Fourier order 88 and the fixed currents, sheets, free
scalars, geometry and loads. On twelve ribbons, the maximum change is
0.0186484 microvolts. Their maximum magnitude changes from 3.136654
to 3.155303 microvolts, so this inverse refinement does not remove the
dominant discrepancy. Splitting both old/new knots, Gauss 12/24
changes either set by less than ``2.20e-12 V``. This is a frozen-state
source control, not a new coupled equilibrium.

The 56/48-state retracing control is
``joined-angle-balanced-p56-cap48-20261116-geometry-original.json``.
It keeps physical fields fixed and inverts their charts at the retraced
points. The maximum ribbon change is 0.444893 microvolts; the largest
defect remains 3.137275 microvolts. Tightening the independent tracer
changes its endpoint voltages by at most ``3.31e-10 V``. Geometry is a
measurable uncertainty, but does not explain the dominant cap residual.
The 77 focused current-basis, geometry, source and adjoint tests pass;
the report is ``moment-ribbon-controls-20261116.xml``. All these
observations preserve the original state hash. Dynamic and complete
magnetic-energy acceptance remain separate requirements.

The original interface grids differed (256 versus 288 longitudes).
The comparison rejects that mismatch; a new ``-interfaces-nv288``
observation of the unchanged baseline state supplies identical physical
points for both states. Electric approach contrasts change little and
continue to vanish with distance; no persistent jump is exposed. The
comparison embeds its executable source and hashes every input. The
corrected unique-path source archive is
``balanced-angle-reproducible-sources-20261116.tar.gz`` (SHA-256
``ea57a065b58ac93d38956996114c231cd1d014aa181e1be4d8db2fc0fda387a7``).
There is no running coupled solve from this recipe and no new dynamic
or full-energy acceptance.

``balanced-angle-independent-reference-20261116.json`` repeats the
same twelve integrated-current comparisons with the preserved voltage
reference. Closed-patch RMS discrepancy increases from 67.05 to
144.74 microamps; the reference's meridional sensitivity is 5.72
microamps. Cap/crossing discrepancies change little (3.333/6.311
milliamps), and are below that reference's much larger corresponding
refinement differences. Those differences are sensitivities, not
complete error bounds: reference longitude order remains fixed and
its own closed-line current mismatch is retained. This evidence does
not permit calling either formulation fully converged.

Two earlier controls concern the completed 48/40 angle state, **not**
the subsequent 56/48 state. ``-load-geometry`` keeps physical points,
currents and the drive fixed while substituting the oriented fitted
field-line tangent only in the load direction. The direction difference
is at most ``9.52e-8``; the largest ribbon sensitivity is 1.17910
microvolts. The prescribed drive's direction sensitivity is recorded
separately and often cancels much of the load contribution. Neither
substitution improves the ribbon RMS: it changes from 0.537933 to
0.698320 microvolts for the load alone, or 0.596583 for load and drive.
These are sensitivity observations, **not signed missing terms or
corrected solutions**. A direction-only replacement would not define
a consistent divergence-free background; none is adopted.

``-physical-fac-flux`` independently replaces the transported volume
flux in forty lower and twenty upper off-interface patch observations
by the direct integral of ``alpha*B0.dS``, using the actual IGRF
provider at the mapped physical points. Current coefficients and saved
perimeter fields are unchanged. The largest lower normalized balance
changes only from ``6.84e-9`` to ``6.86e-9``; the upper maximum changes
from ``9.19e-14`` to ``1.16e-12``. Maximum integrated flux changes are
``1.36e-7 A`` and ``3.61e-9 A``, with order-24/48 differences below
``2.42e-14 A``. Thus using the fitted flux in the original check was
not concealing a large off-interface current violation on these paths.
This control excludes crossing patches and sheet endpoints; their
distributional balance remains a separate check. Both reports embed
their executable source and state/input hashes. All sixteen geometry
and retracing tests pass. No geometry or active numerical source is
changed by these observations.

The same state's ``-geometry-original`` control now retraces nine
physical ribbons at longitudes 0.7, 4.6 and 3.4 with independently
integrated IGRF field lines, evaluating the unchanged saved fields at
the displaced physical points through inverse source-chart mapping.
Their RMS changes from 0.650157 to 0.576809 microvolts. The largest
individual change is 0.444894 microvolts: the first cap leg at 4.6
improves from 1.13249 to 0.687601 microvolts. Other paths worsen;
the closed ribbon at 4.6 changes from -0.155658 to -0.377669
microvolts. Maximum endpoint displacement is 17.4 mm, and the tighter
tracer changes a ribbon by at most ``3.31e-10 V``. These are changes
to an observer, not a re-solved geometry refinement. They establish
a measurable geometry contribution but do not explain the whole
remaining mismatch or justify changing the boundary law.

``angle-current-independent-reference-20261116.json`` compares the
same twelve finite-patch currents with the preserved independent
steady-voltage solves, verifying their geometry, basis, load and state
hashes before reusing the reference integrals. Closed-patch current
discrepancies are 66.96/67.05 microamperes RMS for the sine/angle
states, respectively, compared with a 5.72-microampere change between
the two voltage-reference resolutions. The angle-space change alone
therefore does not remove this closed-current discrepancy. The cap
and crossing discrepancies are 0.00344 and 0.00618 A RMS; their
reference-refinement changes are substantially larger, 0.0902 and
0.0579 A. Current observation quadrature changes are below
``5.8e-13 A``. Both voltage references retain longitude order 36;
their meridional difference is not a complete uncertainty bound.
Their conjugate closed-patch currents themselves differ by 11.1 and
52.1 microamperes at the two longitudes. Thus this independent
formulation is informative but cannot be treated as an exact target.
The report embeds its executable observation and input hashes.

Whole-domain compatibility and a polar-space limitation (16 November)
--------------------------------------------------------------------

The completed ``*-20261116-global-voltage`` observations extend the
existing Hodge diagnostics to every closed line and both caps. They
reuse the exact saved states and observed coefficients. The cap
potential difference has only **one common gauge offset** removed,
not a separate offset for each hemisphere. Integration uses conserved
bounded-current flux and splits both endpoint scalar knot sets.

.. list-table:: Global CF endpoint-potential mismatch, microvolts
   :header-rows: 1

   * - Quantity
     - Recoupled 32/24
     - Coordinated 40/32
     - Coordinated 48/40
   * - Closed flux-weighted RMS
     - 1.46367
     - 0.272745
     - 0.121098
   * - Combined cap flux-weighted RMS
     - 26.2955
     - 9.40232
     - 4.15218
   * - Largest sampled cap mismatch
     - 369.146
     - 168.674
     - 91.2079

The cap maxima are near the poles, not the separating curve. Their
angles move from approximately 1.4905 to 1.5086 to 1.5205 as current
degree increases. Gauss orders 4/8 agree in RMS to about ``1e-14 V``.
These are CF potential errors, not pointwise norms of full physical E;
Hodge reconstruction and actual interface traces remain distinct
checks. In particular, the selected ribbons below do not bound the
whole-domain mismatch. The final separating CF traces have RMS
0.0404 microvolts for closed lines and 0.246/0.219 for the cap legs.

An analytic counterexample now identifies an inappropriate regularity
restriction in the current trial. Let ``a`` be the cap angle,
:math:`q=\sin a`, :math:`\rho=\cos a`, and ``v`` the geographic apex
longitude. The existing bounded current modes have the form
:math:`\alpha_m=\rho^m P_m(q)`. For a dipole tilted by angle
:math:`\delta`, the magnetic polar azimuth is instead

.. math::

   w=\operatorname{atan2}(\cos\delta\sin v,\cos v).

The smooth, exactly field-line-constant current

.. math::

   \alpha(\mathbf x)
   =\sqrt{R_M}\,\frac{\mathbf e_1\cdot\mathbf x}{r^{3/2}}
   =\rho\cos w

has many geographic Fourier modes, all with the same linear polar
vanishing. Here :math:`\mathbf e_1` is a unit vector in the magnetic
equator. Direct differentiation gives
:math:`\mathbf B_0\cdot\nabla\alpha=0`. The numerical Cartesian
control agrees to ``8.65e-16`` relative. At any finite polynomial
degree the old trial's limiting :math:`\alpha/\rho` contains only
longitude order one. For the 30-degree tilted-dipole control, its
best possible polar-slope error is therefore 3.528 percent.

This is a restriction of the approximation space, not a quadrature
failure or a failure of Faraday's law. It does not preclude convergence
in weaker norms: degrees 8/16/24/32/40 reduce the manufactured
flux-weighted current RMS error from 0.166 to 0.0109 percent, while
the relative error at :math:`\rho=0.05` is still 1.50 percent at
degree 40. A shrinking polar error region is consistent with the
observed location trend, but this control alone does not quantify
its contribution to the IGRF solved-state mismatch.

A separate approximation with a common :math:`\rho` factor for all
nonzero longitude modes and polynomials in angle represents this
radial dependence at degree eight to roundoff. Longitude order 15
leaves ``1.35e-10`` relative Fourier error. The 128/256-point integration
control changes the old errors by less than ``1.6e-15``. Neither
representation is fitted to a failed ribbon. No solved state, active
current basis, boundary law or physical interface source has been
changed by this isolated test. The subsequent angle-space comparison
above preserves grazing residues, net current and work adjoints but
does not remove every physical ribbon residual.

The executable calculation, source hashes and both quadrature results
are in ``polar-current-space-control-20261116.json``. The full current
source/work, coordinate and boundary error-budget tests pass
(``steady-faraday-space-controls-20261116.xml``: 143 tests). This
does not certify dynamic or full magnetic-energy consistency.

Latest coordinated boundary comparison (16 November, completed)
----------------------------------------------------------------

The second coordinated stage and its independent observer are complete:
``joined-stable-balanced-p48-cap40-20261116`` and ``-checks``.
It solves 13,797 current coordinates in 41 actions and 727 seconds,
meeting the requested ``1e-10`` target with ``9.32148e-11`` relative
work. Its state SHA-256 is
``e499ae5e4a5a0badda2140609ee16c451c449894461e31c868ca38b89e76bac7``.
No load law, prescribed forcing or geometry is changed. The original
two and additional eight longitude sets are now observed together.

.. list-table:: Same ten longitudes and physical paths, microvolts
   :header-rows: 1

   * - Quantity
     - Recoupled 32/24 currents
     - Coordinated 40/32 currents
     - Coordinated 48/40 currents
   * - Maximum of 30 ribbon defects
     - 14.4351
     - 3.28061
     - 1.15681
   * - RMS of 30 ribbon defects
     - 6.52477
     - 1.17906
     - 0.463728
   * - Maximum of 120 lower surface loops
     - 0.413631
     - 0.782656
     - 0.0100804
   * - Maximum of 20 upper surface loops
     - 0.160157
     - 0.000948731
     - 0.000043776

The current-degree labels abbreviate coordinated refinements of source,
scalar, longitude and logarithmic spaces, not current-only experiments;
their exact settings are below. From the middle to final stage, 25/30
ribbons, 119/120 lower loops and 18/20 upper loops improve. This is
substantial convergence on the tested finite paths, not monotone
improvement everywhere. Maximum normalized ribbon defect is
``1.32238e-7`` of the path electric scale. Lower/upper normalized
surface circulations are at most ``5.11186e-11``/``3.14592e-13``.

Path quadratures 12/24 change the final ribbons by at most
``2.40143e-12 V`` and lower/upper loops by
``5.85869e-11``/``7.69984e-12 V``. The last number is appreciable
relative to the smallest upper-loop residuals; those should not be
interpreted more accurately than that control. Normalized lower/upper
current-balance maxima are ``1.22627e-8``/``1.93097e-13``. The lower
current check does not improve with every refinement either.
``coordinated-boundary-comparison-20261116.json`` records these numbers.

This separates two former limitations: coordinated current spaces
reduce the endpoint-potential mismatch, while the accompanying scalar
refinement resolves most of the lower surface-curl error. Existing
fixed-field current-work quadrature controls are much smaller. It is
not yet a complete error budget: geometry, source inversion and
algebraic sensitivity must still be bounded on this exact state.
Nor is it a dynamic trajectory, a reconstructed volume Faraday check,
or an independent magnetic-energy acceptance. In particular, the
retained steady work equations are a weak compatibility condition,
not three pointwise curl equations. The surface/ribbon distinction
is derived in ``docs/source/igrf_validation.rst``.

The same-state geometry audit has also completed. The existing
``ribbon_geometry_check.py`` now accepts ``--coupled-solve`` and both
closed and cap paths. It retraces the exact labelled lines, inverts
the old source chart at displaced endpoints, and keeps the solved
physical fields fixed. Positions, path tangents and their cross term
are distinguished. A tighter independent tracer recomputes the whole
voltage, not just its tangents. All 16 geometry/observer tests pass,
including an analytic Cartesian ideal voltage on tilted dipole lines.
The additional 74 source/work, scalar, basis and error-budget tests
also pass; their only warning concerns pytest's existing XML metadata
format. Ruff and the warning-fatal Sphinx dummy build pass.

The two records ending ``-geometry-v3p4`` and ``-geometry-original``
check three longitudes at global Gauss orders 12/24. These rules
control the geometry *difference*; the original knot-split observer
remains the absolute-voltage reference. Their largest geometry-change
quadrature difference is ``9.79e-11 V``, and the tighter tracer changes
a ribbon by at most ``3.31e-10 V``. Endpoint displacement is at most
0.0174 metres and source-chart inversion error below 0.38 micrometres.

On the worst original ribbon, cap 3.4/leg 0, retracing changes
-1.15682 to -0.978829 microvolts: geometry explains a measurable
0.177986 microvolts, not all of the residual. At cap 4.6/leg 0 it
changes +0.417216 to -0.027679 microvolts, whereas the closed 4.6
ribbon worsens from -0.161630 to -0.383645 microvolts. Thus remaining
sub-microvolt errors cannot all be attributed to current-space order,
nor can these observer-only changes be claimed as an improved coupled
solution. No geometry is replaced in the solved model. The source
snapshot is ``coupled-ribbon-geometry-sources-20261116.tar.gz``.

The final state's electric Hodge attribution is complete too, in
``joined-stable-balanced-p48-cap40-20261116-voltage``. Sampled relative
reconstruction errors are ``1.14e-10`` below and ``1.61e-10`` above.
The six original ribbon defects remain primarily CF endpoint-potential
differences. Their DF contributions are at most 0.000491 microvolts;
the retained signed Hodge reconstruction contribution reaches
0.00681 microvolts. Thus small surface curl does not by itself explain
or remove the remaining endpoint mismatch.

``global-closed-voltage-comparison-20261116.json`` reuses the existing
``closed_voltage_check`` to integrate over the whole closed-line region
in both angle and longitude, rather than just the selected ribbons.
The transported-flux-weighted RMS of the CF potential difference is
1.46367, 0.272745 and 0.121098 microvolts over the three coordinated
states. Gauss orders 8/16 per scalar interval agree to the reported
precision. This RMS uses the complete observed scalar, not the
historical degree-40 spectral subtotal also returned by that helper.
It remains a CF diagnostic with Hodge reconstruction uncertainty,
not a pointwise norm of the complete electric field or a cap/interface
acceptance. The executable calculation and input hashes are preserved.

The fixed-space iteration control
``joined-stable-balanced-p48-cap40-tight-20261116`` retains
the source/scalar/current spaces, quadrature, geometry and forcing,
starting from the completed state. Its only solver change
is a ten-times tighter ``1e-11`` work target, with one bounded
80-direction cycle. The same ten-longitude observer runs afterwards.
Both the solve and its independent observer have completed. The solve
meets the ``1e-11`` target: ``9.84637e-12`` in 41 actions and
705 seconds. Its state SHA-256 is
``49b875ccee1bdd16289c1bd98175bead6f311e9c2cab361400e0f24361eb0ba2``.
The 30 ribbons change by at most 0.166214 microvolts (RMS change
0.0710902). Their maximum increases from 1.15681 to 1.26107
microvolts and their RMS from 0.463728 to 0.488800; only ten improve.
Thus iteration error is measurable, but tighter iteration does not
remove the physical residual or improve every observer. This is an
iteration-sensitivity measurement, not a rigorous error bound.

The new normalized ribbon maximum is ``1.37788e-7``. Lower/upper
loop maxima are 0.0109542/0.000061675 microvolts; their changes from
the preceding state are at most 0.00119277/0.000028557 microvolts.
Quadrature changes remain small: ``2.93e-12 V`` for ribbons and
``4.67e-11``/``9.18e-12 V`` for lower/upper loops. Normalized
current-balance maxima are ``1.24721e-8``/``2.45816e-13``.
``fixed-space-iteration-comparison-20261116.json`` records the complete
comparison. The earlier geometry and Hodge controls remain controls
of their exact preceding state; they are not silently reassigned to
this tighter state. All stored states and observations are preserved.

The controlled evidence therefore identifies substantial conditioning
and coupled scalar/current approximation errors in the earlier steady
calculations, plus measurable geometry and iteration contributions at
the remaining microvolt scale. It does not identify a failure of the
continuum steady Faraday requirement. Neither does it prove uniform
interface accuracy, independent source-inverse convergence everywhere,
or dynamic magnetic reconstruction/energy validity. Those remain
separate gates rather than reasons to modify the boundary physics.

Stable complete current coordinates (16 November, completed comparison)
----------------------------------------------------------------------

``joined-stable-current-p32-m40-20261116`` retains the same 6,117
current degrees of freedom and both source/free-scalar spaces as the
completed comparison below. It changes numerical coordinates, not
the physical approximation or boundary conditions. Cap numerators
are evaluated with the verified three-term recurrence; the actual
grazing residue, rather than an arbitrary orthogonal coefficient,
sets the tied transmission source. Closed logarithmic modes have
their exact retained polynomial projection subtracted. One bounded
cap coefficient enforces the same global net-current constraint.

The fresh preconditioner treats both boundaries and all current
families together in longitude blocks. Its longitude average and
scalar positive loads apply only to the inverse; the physical operator
retains the full IGRF geometry and Hall/impedance tensors. QR of the
Poisson-whitened source maps avoids a Gram factorization. A rank-one
constrained inverse imposes net-current balance without truncation,
regularization or compensating physical sources.

All 35 focused tests pass in 16 seconds. They include preserved
physical source fields and work, both interface liftings, a 100-digit
analytic-moment reference, the complete isotropic dipole current norm,
and independent lower/upper volume/logarithmic/sheet fluxes. The direct
norm test caught a Fourier-ordering mismatch in the new inverse before
the coupled run: FAC coordinates interleave cosines/sines, whereas
scalar coordinates group them. This was repaired and is covered by the
test; it was not a defect in the preceding physical operator.

The broader source, scalar and manufactured-equation set passes all
89 tests in 25 seconds. Ruff checks/formatting and the warning-fatal
Sphinx dummy build pass. The source snapshot is
``stable-current-sources-20261116.tar.gz`` with SHA-256
``228552dff820e3309e8b053beb51f20d0a60f7aff04ed47f256db4d17e17a216``.

The new run starts from the completed restart-240 solution and uses
a ``1e-10`` target in its new scaled-work norm. Residual values across
these coordinate systems are not directly comparable. The solve and
independent physical observer have now both completed. All six ribbons
improve without any change in physical resolution or load law:

.. list-table:: Same physical ribbons, microvolts, quadrature order 24
   :header-rows: 1

   * - Region, longitude, leg
     - Previous restart-240 state
     - Stable coordinates, final state
   * - Cap, 0.7, 0
     - -38.0745
     - +10.6985
   * - Cap, 0.7, 1
     - -31.4455
     - -2.82735
   * - Closed, 0.7, 1 minus 0
     - -3.67631
     - -3.58966
   * - Cap, 4.6, 0
     - -74.7313
     - -11.3139
   * - Cap, 4.6, 1
     - -24.2675
     - -7.92796
   * - Closed, 4.6, 1 minus 0
     - -0.990746
     - -0.378756

The final state hash is
``ec444cc97cf3acfa9ea0ecb23301b40e59b27a402f70f74bca9ce88e16eb5956``.
It reaches ``1.41004e-10`` after three cycles and 364 actions, taking
1,265 seconds. GMRES returns its cycle limit, **not** its ``1e-10``
target. Lower/upper surface-loop maxima fall from 33.2960/0.312919
to 21.3641/0.171854 microvolts. Quadrature orders 12/24 change ribbons
by at most ``7.80e-13 V`` and lower/upper loops by
``1.24e-11``/``4.10e-12 V``. Maximum normalized current defects are
``6.02e-9`` below and ``5.06e-14`` above.

This is evidence for a substantial algebraic-conditioning contribution,
not proof of full Faraday, interface or dynamic convergence. The same
quadrature gives a boundary power balance, not an independent magnetic
volume-energy check.

The completed first cycle is now independently observed in
``joined-stable-current-cycle01-20261116-checks``. It reaches
``1.69400e-10`` in the new norm, still above the requested target.
At unchanged physical resolution the six signed ribbon defects are
``+10.9126, -3.35173, -3.61774, -12.0581, -7.95198, -0.423964``
microvolts, in the same order as the table below. All six improve over
the previous completed state, although the first closed ribbon only
slightly. The largest lower/upper surface loops are now
23.4998/0.183476 microvolts. Comparing this checkpoint with the final
state changes the six ribbons by at most 0.744207 microvolts. This is
a measured iteration sensitivity, not a rigorous remaining-error bound.
The checkpoint hash is
``f39b5ac615e042bb03a7bb1beb2e5611b325f20a2b87659ca4d378041e5eac2b``.

``actual-cap-seed-conditioning-20261116.json`` tests the actual previous
state, rather than a manufactured worst-case polynomial. At ten
specified angles, high-order coefficient cancellation reaches about
``4.4e6``; an earlier denser sampling found values near ``7.8e6``.
Nevertheless, direct old-coordinate evaluation differs from an
80-digit Legendre recurrence by at most ``6.64e-11`` relative to each
tested mode's maximum profile. Import into the new coordinates differs
by at most ``5.89e-10`` in that same per-mode norm. These errors alone
do not account for the earlier part-per-million ribbon discrepancy.
The numerical concern is solving and testing in nearly dependent
directions, not simply a grossly inaccurate evaluation of the saved
physical field. The report includes its executable calculation; none
of these per-mode norms is a magnetic-energy or ribbon-error estimate.

The largest lower loops have opposite signs in adjacent patches sharing
the ``u=1.5125`` edge, away from the separator ``u=1.5``. This motivates
a controlled scalar-space test; it does not identify a physical jump.
``joined-stable-lower-k192-20261116`` holds the final FACs, sheets,
source inverse and upper boundary fixed, and changes only the lower
scalar from 96 to 192 intervals at order 56/degree five. The source
quadrature remains 192 intervals, 192 longitudes and order 16.
The shared ``SurfaceForm`` assembly is reused. Its saved report and
observer explicitly distinguish this conditional control from a new
coupled equilibrium. Forty tests pass, including independent analytic
field cancellation and exact preservation of every frozen saved array.

This scalar-only control and its physical observer have completed in
144 and 57 seconds, respectively. The state hash is
``5e900692cec5bfc00abc9f8d815d4b781bc9fa6a2b6f763800aef216d4e85e3b``.
Every frozen array is exactly equal to its parent's: FAC/sheet
amplitudes, lower/upper source potentials and charges, and the upper
scalar and its work. Only the lower free scalar and its work change.
The retained lower scalar residual is ``2.06440e-11`` relative to its
forcing; this is not a complete current-work residual.

.. list-table:: Fixed-current lower-scalar refinement, microvolts
   :header-rows: 1

   * - Quantity on identical physical paths
     - 96 intervals
     - 192 intervals
   * - Largest lower surface circulation
     - 21.3641
     - 0.467910
   * - Largest upper surface circulation
     - 0.171854
     - 0.171854
   * - Cap ribbon, 0.7, leg 0
     - +10.6985
     - +10.6459
   * - Cap ribbon, 0.7, leg 1
     - -2.82735
     - -2.83153
   * - Closed ribbon, 0.7
     - -3.58966
     - -3.59693
   * - Cap ribbon, 4.6, leg 0
     - -11.3139
     - -11.3526
   * - Cap ribbon, 4.6, leg 1
     - -7.92796
     - -7.93062
   * - Closed ribbon, 4.6
     - -0.378756
     - -0.381531

Path orders 12/24 change lower loops by at most ``1.99e-11 V`` and
ribbons by ``9.57e-13 V``. The lower current-continuity norm remains
``6.02e-9``; upper checks are identical. The 45.7-fold reduction in
surface circulation isolates a lower scalar approximation error.
The largest ribbon change is only 0.0526 microvolts, so this error
does **not** explain the remaining field-line compatibility mismatch.
Neither the current equations nor their omitted test directions were
changed. Recoupling and separating current-space from iterative/source
errors remain necessary; the conditional result is not a converged
magnetic steady state or energy/dynamic acceptance.

The unchanged common-ideal-voltage counter-test and manufactured
closure tests also pass (nine tests). They establish that surface curl
and endpoint compatibility are distinct, legitimate steady Faraday
requirements, not consequences of retaining displacement current.
The shared lower load now lives with ``lower_surface_closure.py``
rather than in a historical conditional-current driver; its physical
tensor and units are unchanged. Sources for this control are preserved
in ``lower-scalar-control-sources-20261116.tar.gz``.

Same-state electric decomposition and recoupling (16 November)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``joined-stable-lower-k192-voltage-20261116`` observes, rather than
imposes, a global Hodge decomposition on each sphere. It reconstructs
the physical boundary laws from the exact saved source and free
scalars. The Poisson inverse is used only to measure electric CF/DF
parts, not to filter or replace the physical field. The lower/upper
area-weighted sampled relative reconstruction norms are ``6.44e-9``
and ``9.65e-11``. These are projection diagnostics, not error bounds
for untested points or the physical solution.

The signed ribbon decomposition in microvolts is:

.. list-table:: Direct ribbon = CF mismatch + DF + reconstruction
   :header-rows: 1

   * - Region, longitude, leg
     - Direct
     - CF
     - DF
     - Reconstruction
   * - Closed, 0.7
     - -3.59693
     - -3.59563
     - +0.000876
     - -0.002177
   * - Cap, 0.7, 0
     - +10.6459
     - +10.6078
     - +0.039884
     - -0.001795
   * - Cap, 0.7, 1
     - -2.83153
     - -2.87336
     - +0.035037
     - +0.006788
   * - Closed, 4.6
     - -0.381531
     - -0.381799
     - +0.002717
     - -0.002449
   * - Cap, 4.6, 0
     - -11.3526
     - -11.4031
     - +0.050746
     - -0.000209
   * - Cap, 4.6, 1
     - -7.93062
     - -7.89082
     - -0.046915
     - +0.007113

Path orders 12/24 change each reported component by at most
``1.36e-12 V``. No ribbon residual supplies a solve datum. The scalar
coefficient hash is
``5f381781e7265cda26f0b2ea83f3a9bff63c84b4cb78df6e3c359f21218fe64e``;
the observed physical state remains
``5e900692cec5bfc00abc9f8d815d4b781bc9fa6a2b6f763800aef216d4e85e3b``.
The dominant remaining error is therefore an endpoint-potential
compatibility mismatch. Source/iteration versus current-space errors
must still be separated; this decomposition does not choose between
them or prove interface/volume reconstruction.

``coupled_voltage_check.py --hodge`` can reuse these exact coefficients
and pair their CF/DF parts with all retained current tests and an
explicitly extended set. The source adjoint is the existing work
identity, including volume, logarithmic, sheet and transmission terms
and both source means; this diagnostic is **not** a new independent
physical verification of that identity. Additional test directions
change no state. Moment norms are in audit work units, not pointwise
voltage or magnetic-energy norms. The first extension uses closed
degree/order 40/48 and cap 32/40, preserving logarithmic order 32.
Twenty-one tests verify the new diagnostic, including independent
analytic CF/DF recovery, direct physical current pairings and gauge
invariance. Both source versions are archived as
``coupled-voltage-sources-20261116.tar.gz`` and
``coupled-voltage-work-sources-20261116.tar.gz``.

``joined-stable-recoupled-k192-20261116`` re-solves every
FAC, sheet and both free scalars at the refined lower resolution.
It warm-starts directly from the verified conditional state, requiring
no conversion or relaxation of restart checks. Its first complete
cycle has work residual ``1.34325e-10`` and state hash
``2a571fdf8a754f212de6fc6e02a2f80aeec00f78a3a73c11d45cf5d6907dd0c7``.
The independent first-cycle observer finds lower/upper surface loops
of 0.445095/0.166984 microvolts, with a largest ribbon of 11.0090
microvolts. The final solve and independent observer have now completed.
The final state hash is
``054b0b7988a661624ea095ae34de6820cde435acfebab08243631b1a1dc415ae``.
After 364 actions and 1,282 seconds its relative work residual is
``1.18294e-10``: the cycle limit is reached, not the ``1e-10`` target.
The final lower/upper loop maxima are 0.413631/0.160157 microvolts.
The six ribbons, in the earlier table's order, are
``+10.3493, -2.31900, -3.57284, -10.5387, -7.83387, -0.323770``
microvolts. These correspond to relative defects between ``6.73e-8``
and ``7.32e-7`` in the reported path normalization. The largest ribbon
change from the first cycle is 0.470273 microvolts. This remains an
iteration-sensitivity observation, not a certified remaining bound.
Recoupling preserves the surface improvement but does not remove the
endpoint mismatch. No dynamic or independent volume-energy result is
claimed by this steady comparison.

The extended current tests have also completed, without changing the
conditional state's electric fields. Their largest CF moments occur
at closed degree 33 (32 retained), cap degrees 27/26 (24 retained), and
sheet longitude order 33 (32 retained). The cap-0/cap-1 CF moment norms
increase from ``2.21e-15``/``1.56e-15`` in the retained tests to
``1.04e-13``/``7.94e-14`` in the extended tests. These are coordinate
work norms, not physical voltage-error bounds. In particular the
orthogonal residue coordinate changes when its polynomial space grows;
the bounded polynomial peaks identify genuinely added directions.
This supports a coordinated current/scalar refinement, rather than
another lower-scalar-only refinement or a change to Faraday's law.

The coupled driver now accepts a cap refinement and embeds a stable
saved current state into nested spaces. It preserves the physical
grazing residue and sheets, and compensates for the changed polynomial
projection of the logarithm. Simply padding orthogonal coefficients
would not preserve these functions. Source and free-scalar fields are
recomputed from the unchanged warm-start currents; no electric check
is inserted into the forcing. Geometry/input hashes remain required.
Legacy-coordinate restarts retain their stricter unchanged-space rule.

Twenty-seven current-basis tests pass, including the new 32/40 cap
space checked against 100-digit exact beta moments, both boundary
fields/work, and nested source/interface preservation. The broader
source/current/error-budget suite passes 162 tests. On the actual
completed state, embedding closed 32/40 to 40/48 and cap 24/32 to
32/40 changes cap-profile RMS by less than ``9.62e-13`` relative;
closed/sheet profiles change by less than ``3.48e-16``. The explicit
net-balance adjustment is ``3.39e-20`` in source-coordinate units.
The intended coupled comparison retains the refined lower scalar
192/56/5 and increases the upper scalar from 96/36/5 to 192/48/5.
Source inverses, load laws, geometry and forcing remain unchanged.

Coordinated current/scalar refinement (16 November, completed)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``joined-stable-balanced-p40-cap32-20261116`` and its original-path
observer have completed. This changes the coupled approximation from
6,117 to 9,549 current coordinates as specified above, with both
boundary scalars and all currents free. GMRES reaches its ``1e-10``
target after 44 actions: the final scaled residual is ``9.62589e-11``
and the solve takes 439 seconds. Different seeds and spaces prevent
treating this timing as a standalone speed comparison. The state hash is
``3cdf96fbe9b57b5a0700d836498a9504ba44db8b1739c926efc9f4d512ba9296``.

.. list-table:: Independent fixed-path comparison, microvolts
   :header-rows: 1

   * - Physical check
     - Recoupled 32/40, cap 24/32
     - Coordinated 40/48, cap 32/40
   * - Cap ribbon, 0.7, leg 0
     - +10.3493
     - -0.831078
   * - Cap ribbon, 0.7, leg 1
     - -2.31900
     - +0.644216
   * - Closed ribbon, 0.7
     - -3.57284
     - +1.07790
   * - Cap ribbon, 4.6, leg 0
     - -10.5387
     - +1.98451
   * - Cap ribbon, 4.6, leg 1
     - -7.83387
     - +0.460139
   * - Closed ribbon, 4.6
     - -0.323770
     - +0.643671
   * - Largest lower surface loop
     - 0.413631
     - 0.782656
   * - Largest upper surface loop
     - 0.160157
     - 0.000879501

The largest ribbon decreases by a factor of 5.31, and five of six
ribbons improve. The last closed ribbon and lower-loop maximum worsen;
this is not uniform convergence. Current-balance defects remain small:
maximum normalized lower/upper values are ``6.21e-9``/``2.75e-14``.
Path orders 12/24 change ribbons by at most ``1.31e-12 V``, lower
loops by ``6.65e-11 V``, and upper loops by ``4.66e-12 V``.
These path uncertainties are well below the remaining defects, but
they do not bound the source inverse, work assembly or solver errors.

The final coarse state's electric decomposition is independently
recorded in ``joined-stable-recoupled-k192-voltage-20261116``. Its
largest ribbon is -10.5387 microvolts: -10.5900 CF, +0.051349 DF,
and -0.0000638 reconstruction. Its extended current-test peaks remain
at closed degree 33, cap 26/27 and sheet order 33. Thus the earlier
conditional-state diagnosis survives a complete recoupling.

The coordinated physical improvement supports a finite-space
contribution to endpoint incompatibility. It does not isolate a
current-only effect, since the upper scalar was refined with it, nor
does it establish full interface/volume reconstruction. The observed
boundary power balance still uses the assembly quadrature and is not
an independent magnetic-energy test. Broader longitude observations
and the new state's electric/work decomposition follow this comparison.
The solve sources are preserved in
``coordinated-current-sources-20261116.tar.gz`` (SHA-256
``7d725377fce5cbb291d52c1fc7fbc493636c0b2b00523eaca8b860ac7f537ea7``).

The broader observers have completed on the same two states, at
longitudes ``0.2, 1.0, 1.8, 2.6, 3.4, 4.2, 5.0, 5.8`` radians.
Both quadrature orders use unchanged physical patch bounds. Of the
24 ribbons, 20 improve. Their RMS defect falls from 6.38810 to
1.20543 microvolts; their maximum falls from 14.4351 to 3.28061
microvolts. All eight closed ribbons improve, with RMS 2.40428 to
0.763505 microvolts. The 16 cap ribbons have RMS 7.63685 to 1.37409
microvolts; four individual cap ribbons worsen. All 16 upper surface
loops improve, with maximum 0.158745 to 0.000948731 microvolts.
Only 13 of 96 lower surface loops improve: their RMS increases from
0.121548 to 0.246888 microvolts and maximum from 0.347358 to 0.751752.
Thus the endpoint result is not confined to the original two
longitudes, but the lower surface equation remains a separate error.
Records are ``joined-stable-recoupled-k192-broad-checks-20261116``
and ``joined-stable-balanced-p40-cap32-20261116-broad-checks``.

The new state's electric decomposition has completed too. Its worst
original-path ribbon, +1.98451 microvolts, consists of +1.98288 CF,
+0.003131 DF and -0.001499 reconstruction. The other five likewise
remain primarily endpoint-potential differences, not rotational E.
The new extended-current test peaks move with the retained cutoffs:
closed degree 41 (40 retained) and cap degree 35 (32 retained).
Extended closed CF work norm is ``2.92e-16`` compared with
``1.30e-15`` in the preceding extension; cap norms are now
``3.32e-14``/``2.54e-14`` versus ``1.01e-13``/``7.64e-14``.
The test sets differ, so these are spectral-location evidence, not
like-for-like physical error bounds. Additional sheet moments no
longer dominate. Source quadrature and logarithmic-order controls
remain necessary: logarithmic order 32 was fixed in both stages.

``coupled_voltage_check.py --test-log-order`` now allows that last
cutoff to be checked explicitly; the physical steady driver also
accepts ``--log-order`` from a stable seed. Nothing is silently
discarded or inferred from an older coefficient count. The high-order
cap-coordinate tests now include degree/order 40/48 against independent
100-digit beta moments; all 29 basis tests pass. The source/work and
physical observer tests passed 48 tests before those two additions.

The second coordinated solve is
``joined-stable-balanced-p48-cap40-20261116``: closed 48/56, cap 40/48,
logarithmic order 56, lower/upper source orders 80/88 with 256
longitudes and Gauss order 20. Both boundary scalar degrees are raised
from five to seven, their longitude orders to 72/64; all meridional
interval counts remain 192. It retains the same source degree seven,
geometry, loads and forcing, and warm-starts from the verified refined
state. This explicitly tests more than current resolution alone.
Its command runs all ten-longitude physical observations after solving.
Both stages have now completed; their measured improvements and limits
are summarized at the start of this record. Full acceptance is pending.

Two fixed-state controls have completed while this stage runs.
``joined-stable-balanced-p40-cap32-20261116-log-work`` changes only
the tested logarithmic longitude order from 32 to 48. The 32 added
phases have CF/DF work norms ``4.97e-20``/``1.18e-19``, far below
the added ordinary FAC moments in this coordinate normalization.
This does not identify the logarithmic cutoff as the dominant cause;
these raw moments are not voltage-error or conditioning bounds.

``joined-stable-balanced-p40-cap32-20261116-work-quadrature`` holds
the electric coefficients and retained current space fixed, increasing
current-work quadrature to order 24 and 256 longitudes on both
boundaries. The Hodge coefficient arrays are exactly unchanged.
The change in the scaled complete work vector is ``2.43e-15`` of the
scaled forcing norm, versus the roughly ``9.62e-11`` retained-work
residual itself. Thus this control does not reveal a substantial work
integration error in the tested directions. It does not refine the
electric Hodge projection, bound amplification by the coupled inverse,
or certify the source-field approximation. The two quadratures are
recorded separately as ``rules`` and ``work_rules``; no observed
field is substituted into the equations. The 21 diagnostic tests pass.

The separate older native-potential solve
``joined-boundary-refined-solve-20261115`` has also completed. Its final
physical work residual is ``3.03419e-10`` versus target ``1e-12``, after
32,378 seconds; it is not accepted merely because it finished.
Its state hash is
``db05e2e9a026bf832c185e7d790b6fc060d9fc6324d9e6d08f7d3b3a3484bb3d``.
Its independent final path observation remains separate from the new
stable-coordinate state's checks.

Joint cached follow-through (15 November, improved but incomplete)
-----------------------------------------------------------------

A fixed-space numerical follow-through has completed as
``joined-all-current-logarithmic-r240-p32-m40-20261115``. It preserves all 6,117 current
unknowns and both boundary spaces, and changes only numerical
conditioning. The overlapping closed inverse now includes the 65
logarithmic coordinates alongside all regular closed modes. QR of the
Poisson-whitened source columns avoids factoring their ill-conditioned
Gram matrix directly; it neither truncates nor regularizes them.
The original polynomial-only coordinate scaling is retained, up to
factorization roundoff. Right-preconditioned GMRES minimizes the
reported work residual and uses the same original-forcing tolerance.

The first comparison with this inverse,
``joined-all-current-logarithmic-p32-m40-20261115``, reduced the checked
work residual from ``3.93328e-6`` to ``1.82330e-8`` in its first
60-direction cycle, then to ``1.36797e-8`` and ``1.26314e-8`` in the
next two cycles. These are algebraic improvements at unchanged physical
resolution, not independent Faraday results. The worker was stopped
after preserving all three complete checkpoints; its ``termination.json``
records the decision. The completed comparison resumed cycle three with
240 Krylov directions before restart. The operator, inverse, equations,
source archive and target ``1e-9`` are unchanged. Its independent physical
observer has completed on the final state, rather than being inferred
from a checkpoint's small work residual.

The three longer cycles reached ``9.81371e-9``, ``9.40062e-9`` and
``5.70365e-9``. The final unscaled residual is ``4.40604e-11``. GMRES
returned its three-cycle limit, not its tolerance, after 627 current
actions and 1,883 seconds. The independent observer then took 51 seconds.
No resolution, load law, physical source or equation changed between
this and the unsuccessful overlap attempt. The six signed ribbon
comparisons, in microvolts, are:

.. list-table:: Independent physical ribbons at quadrature order 24
   :header-rows: 1

   * - Region and longitude
     - Leg
     - Overlap attempt
     - Complete log inverse, restart 240
   * - Cap, 0.7
     - 0
     - +7037.16
     - -38.0745
   * - Cap, 0.7
     - 1
     - -4576.96
     - -31.4455
   * - Closed, 0.7
     - 1 minus 0
     - +3878.42
     - -3.67631
   * - Cap, 4.6
     - 0
     - +1.08345
     - -74.7313
   * - Cap, 4.6
     - 1
     - -42.9730
     - -24.2675
   * - Closed, 4.6
     - 1 minus 0
     - -358.410
     - -0.990746

The maximum falls by about 94-fold, but not every ribbon improves.
Orders 12/24 change these voltages by at most ``2.53e-12 V``. The
largest lower/upper surface circulations are 33.2960/0.312919 microvolts,
with path-quadrature changes at most ``3.19e-11``/``5.61e-12 V``.
Maximum normalized lower/upper current defects are ``6.12e-9`` and
``1.67e-13``. These checks share the final state with SHA-256
``1175b92e0ddf26bf06b4b91394921723cb9219a1887cdfda0d8a095842b152c1``.
The earlier millivolt discrepancy therefore had a substantial algebraic
component; it was not explained by independent path quadrature or by
changing the continuum Faraday equations. The remaining tens of
microvolts, and untested interfaces and volume/dynamic identities, are
not thereby validated. The scalar and current approximation errors
still have to be distinguished from the remaining numerical error.

The actual IGRF embedding has 2,737 nonzero entries in its 6,117 by
2,738 map: all log directions are exact, no cap/sheet/tied source leaks
into that correction, and the one mixed constant direction stays in
the old inverse. Analytic dipole tests check the full polynomial/log
inverse against independently evaluated current energy, including
unequal Fourier cutoffs and batched application. All 80 focused tests
pass. The common inverse now lives only in
``current_preconditioning.py`` and is reused by both conditional and
coupled drivers. Sources are preserved in
``all-current-logarithmic-inverse-sources-20261115.tar.gz``. The prior
failed runs and original older worker remain intact. The same-state
physical observations above, not merely the matrix residual, support
the stated improvement.

Cap-coordinate conditioning control
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``cap-current-coordinate-check-20261115.json`` tests another numerical
limitation without changing a running source or any physical space.
With ``q=sin(angle)``, the retained bounded cap functions have the form

.. math::

   \cos^m(a)\,\frac{P_p(2q-1)-(-1)^p}{q},\qquad p=1,\ldots,24.

Their polar envelope makes ordinary polynomial coordinates increasingly
correlated at high longitude orders. The *actual* saved bounded columns,
including their mean-current subtraction, have column-normalized sample
condition numbers about ``3.42e6``, ``5.68e10``, ``4.47e12`` and
``1.25e14`` at orders 8, 16, 24 and 32. Rules with 128/256 Gauss points
give the same scale of ill-conditioning. This is an explicitly stated
flat-chart profile norm, not the physical magnetic-energy condition.

A manufactured highest-degree polynomial belongs exactly to this
retained space. Untruncated QR in the old coordinates gives about
0.406-percent maximum profile error at order 32 on independent points.
A Stieltjes three-term recurrence orthogonalizes the same polynomial
space in the positive weight ``(1-q^2)^m``. It agrees with a separate
100-digit Cholesky calculation using exact beta-function moments to
``2.43e-12`` relative on the specified points. No order, singular value,
physical mode or equation is removed. In the regular source numerator
``q*alpha``, the corresponding exact weight is ``q^2*(1-q^2)^m``;
the old-coordinate error is 0.0644 percent and the independent-reference
agreement of the recurrence is ``1.38e-13``. These are manufactured
coordinate tests, not errors measured on the new coupled state.

This identifies a real finite-precision limitation and a same-space
way to address it. A coupled stable-coordinate solve, consistent source
adjoints and independent field evaluation are still needed to establish
whether it accounts for the remaining ribbon error. The report includes
the executed calculations, input hash and all norm qualifications.

The overlap run and its independent observer have completed. The run
reached its ten-cycle limit, not its requested tolerance: the checked
scaled current-work residual is ``3.70964e-5`` versus ``1e-9``. Its
unscaled relative residual is ``4.07744e-6``. This is an unsuccessful
coupled solve and is not accepted as a new equilibrium. The overlapping
preconditioner did not repair the plateau; in this norm its residual is
larger than the earlier split run's best checkpoint.

The same saved state has maximum lower/upper surface circulations of
80.4035/0.164510 microvolts. Its maximum cap ribbon defect is
``7.03716 mV``; the two closed ribbons are ``+3.87842`` and
``-0.358410 mV``. These are worse than the conditional closed-current
control, not evidence that its improvement survived releasing all
currents. Orders 12/24 change ribbon integrals by at most
``1.61e-12 V`` and lower loop integrals by ``1.97e-11 V``. Maximum
normalized lower/upper current-continuity defects are ``1.09e-8`` and
``1.82e-13``. Path quadrature or a failure to conserve the represented
currents does not explain the much larger endpoint-voltage defect.
This does not bound the spatial approximation or source-inverse error.

The independent common-voltage reference further localizes this state:
at longitude 0.7 the upper cap arc voltages differ by only 28.9/43.3
microvolts, whereas their lower ends differ by about -7.01/+4.62 mV.
Both boundaries use the same geometry and unchanged load laws. The
current-work equations themselves must be solved accurately before
this endpoint discrepancy can be attributed to representation or
formulation. Further spatial refinement of this unconverged result
would not be a decisive test. Reports are
``joined-all-current-overlap-p32-m40-20261115{,-checks}.json``;
the final state and independently sampled fields are saved alongside.

The first run below was stopped after five complete cycles because
its split preconditioner plateaued; all evidence remains. Its completed
replacement is ``joined-all-current-overlap-p32-m40-20261115``, resumed
from cycle three (the smallest checked residual, ``3.93328e-6``).
``current_preconditioning.py`` adds an overlapping, full closed-current
Poisson inverse to the old all-current inverse. In actual saved
coordinates its 2,672 columns reproduce pure closed sources exactly,
with zero cap, sheet, tied or logarithmic contribution. Only the mixed
constant coordinate remains exclusively in the old block. Tests verify
the embedding and an analytic strongly coupled old/new block example.
No physical equation, source, coordinate scale or spatial resolution
changes in this restart. Its sources are in
``all-current-overlap-sources-20261115.tar.gz``.

The closed-only improvement identified a coupled error: its cap and
mixed-current work rows worsened when those amplitudes remained fixed.
``joined-all-current-p32-m40-20261115`` therefore releases all 5,269
saved current/sheet/log coordinates, adds 848 omitted closed modes, and
readjusts both free boundary scalars on every action. This is not another
frozen-cap correction. The physical source/adjoint preparations are in
``boundary_current.py``; the complete current solve and independent
path observer are ``coupled_current_solve.py`` and
``coupled_current_checks.py``.

The source maps preserve the lower/upper sign difference, both upper
sheet divergence/curl measures, the lower transmission lifting and
logarithmic product rule, and the mean-free spherical Green inverse.
Cap Fourier modes also retain their chosen cosine-power pole envelope;
the new regression tests caught its omission in an initial, unused
draft. No preceding calculation used that draft. Independent source
inversion and work comparisons now pass on both boundaries, including
nonzero source means, paired/unpaired logs and arbitrary scalar gauges.
The joint condensed solve matches an explicitly assembled full system
with Hall asymmetry. Analytic dipole tests independently check upper
flux orientation and the field-line tangent mapping.

This uses the joined scalar trial: lower 96 intervals/Fourier 56/degree
five and upper 96/36/five. It is not an exact change of coordinates in
the older lower-potential trial. Continuity and the weak interface flux
balance come from the joined scalar equation; independent paths must
check their finite-resolution accuracy. The known transmission source
terms are retained. No observed ribbon enters the forcing, no singular
value is truncated, and no small diagonal term is added. The complete
boundary operator is applied freshly; the old coupled factor and the
longitude-averaged closed Poisson metric are preconditioners only.

Preparation took 287 seconds and each complete action about 2.6 seconds.
The first 60-direction cycle has a checked scaled work residual of
``7.02219e-6``, not yet the requested ``1e-9``. The observer followed
the overlap run automatically, comparing lower/upper surface loops,
lower sheet-crossing loops, independently integrated FAC flux, and closed/cap ribbons at
quadrature orders 12 and 24. These observations use the same saved
state and physical paths as the preceding controls. Full magnetic
continuation, volume energy and dynamic acceptance remain separate.
The numerical sources are preserved in
``all-current-cached-sources-20261115.tar.gz``. None of the older running
solve's eighteen numerical dependencies has changed.

Analytic endpoint and conditioning controls
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The cached work maps now also pass an analytic ideal-voltage test,
described under "Surface Faraday versus full steady Faraday" in
``igrf_validation.rst``. It uses Cartesian derivatives of a dipole
field-line potential, not an assembled matrix to manufacture forcing.
The same potential cancels complete boundary work for volume, sheet
and logarithmic source tests. Changing only the upper potential keeps
both surface curls zero but introduces the expected endpoint mismatch.
The separate independent-equation regression group passes 242 tests.

A second analytic control isolates the difficulty of current-space
conditioning from physical inconsistency. On an axisymmetric unit
dipole with constant ``etaP=1`` and ``etaH=0.6``, eliminating the free
scalar to make ``E_phi=0`` gives

.. math::

   K_\phi=\frac{\eta_H}{\eta_P}b_{0r}K_\theta,
   \qquad
   E_\theta=\left(\eta_P+\frac{\eta_H^2}{\eta_P}\right)
   b_{0r}^{\,2}K_\theta.

Here ``b_0r`` is the *unit* main field's radial component. The finite
condensed operator agrees with this independently weighted current
form to ``4.65e-9`` relative Frobenius norm for P0--32 plus one closed
logarithmic current. This does not bound each small-eigenvalue error.
No equatorial resistance floor or singular-value truncation is used.

The unweighted current Gram condition number rises from ``1.43e7``
for the polynomials to ``3.08e10`` when the logarithmic shape is added.
The physical condensed work condition numbers are ``1.36e7`` and
``9.51e9``. Scaling with each *complete* current Gram reduces the work
conditions to about 691/693; the physical grazing-angle weight remains.
Thus splitting strongly correlated polynomial/logarithmic directions
can make a numerical inverse poor even though the physical load and
its elimination are consistent. This motivates a conditioning check;
it does not establish the cause of the IGRF plateau by itself. The
reproducible test is
``test_axisymmetric_hall_elimination_keeps_grazing_resistance`` and its
recorded metrics are in ``closed-current-conditioning-tests-20261115.xml``.

Current result: boundary-space isolation (15 November)
------------------------------------------------------

The coupled follow-through ``joined-boundary-refined-solve-20261115``
has been started from the completed
``joined-boundary-refined-preparation-20261115``. It uses the verified
eight-knot cap refinement (13,607 lower coordinates), the 96-interval,
degree-five, Fourier-36 upper scalar (14,528 coordinates), and all
5,269 original regular/logarithmic current and sheet coordinates.
The geometry, boundary laws and current-source inverse spaces are
unchanged. Every lower/current equation remains free. Upper static
condensation is an algebraic block solve, not a dynamical restriction.

The saved raw lower work inverse is added to the historical coupled
preconditioner. Neither defines the physical residual: every action
and the final audit still use the complete independently evaluated
Hall/Pedersen and upper work. The new scalar rows enter the residual
norm. No cross-work term, current mode, small singular value, or
physical interface is discarded. The fixed-current correction is
only the initial guess; it is not accepted as an equilibrium.

Setup exposed a wasteful dense solve of the historical coordinate
map. The original 12,311-square array has exactly 12,311 nonzero
entries, with scales from 0.134 to ``1.61e19``. Its warning reflects
coordinate units, not demonstrated field cancellation: the prepared
raw coefficient residual is ``1.14e-20`` relative and ``5.69e-14``
absolute. Conversion now uses sparse LU and reuses its factors, rather
than factorizing a dense scaled permutation. The physical raw-work
factor retains its nonsymmetric Hall part. Tests cover nonorthogonal
maps, permuted scales spanning 31 decades, multiple right-hand sides,
the full coupled solution, affine driving, and checkpoint restart.
The relevant suite passes 179 tests; Ruff checks pass. Sources are
preserved in ``joined-coupled-refinement-sources-20261115.tar.gz``.
An additional 224 independent equation/observer tests pass. The physical
transfer audit ``joined-coordinate-transfer-check-20261115.json``
evaluates the coordinate conversion error on all twelve original
paths: maximum edge and loop changes are respectively ``4.51e-17``
and ``2.71e-17`` V. This checks the conversion, not the steady equations.
The independent validation command is queued to start after the coupled
process completes; it will use the new final state and its fresh audit.

No new coupled Faraday result is available yet. Its independent
surface/ribbon, current-continuity, boundary-power and potential-
continuation checks must use the exact completed state. Those steady
checks still do not certify full volume energy or dynamics.

The first saved correction is observed separately in
``joined-boundary-refined-electric-step1-20261115``. The source-work
residual changes only from ``3.034749e-10`` to ``3.034589e-10``; this
is not evidence of solver convergence. The saved electric Hodge fields
give maximum cap ribbon 60.2008 microvolts, closed ribbon 65.1669
microvolts, and lower closed/cap/crossing loops 60.7552/30.3726/41.0146
microvolts. The upper cap loop is 0.214047 microvolts. The first
correction changes these path measurements by at most 0.01444
microvolts, so it has not yet repaired the remaining physical defect.

This is a fast observation of the operator's electric reconstruction,
not a new independent magnetic Green check. Its quadrature is split at
both physical-potential and electric-inverse knots; orders 12 and 24
change the reported integrals by at most ``1.42e-12`` V. That bounds
this path integration sensitivity only, not the source inverse or
the spatial solution error. ``observe_steady_iterate.py --electric-only``
labels the incomplete independent checks explicitly. Fourteen tests
cover immutable checkpoints, affine drive, seed/iterate and CF/DF
ordering, and analytic gradient/rotated-gradient integrals at both
spheres. All running numerical-source hashes remain unchanged.
The broader corrected-solve, manufactured-closure, independent-reference
and complete-work regression group passes 127 tests; this verifies the
diagnostic implementation, not acceptance of the unfinished trajectory.

Why the first coupled correction barely moves
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``joined-first-correction-budget-20261115`` partitions the exact saved
seed residual and first homogeneous action using the running solver's
own row scaling. Regular/sheet-current equations contain 98.4372% of
the seed's squared residual, and closed-log-current equations contain
1.56276%. These are current-mode *induction/work* equations, not a
failure of the separately checked current-continuity identity.

The proposed search direction instead puts 99.6824% of its squared
action into the newly added lower-potential rows. Its work norm is
73.601 times the starting residual and its alignment with the negative
residual is only 0.010274. Consequently the minimizing coefficient
is 0.000139588. This explains the negligible first update: the old
coupled inverse and additive lower inverse have not yet balanced the
new cross-coupling. It does not establish that later Krylov directions
will fail, nor that the governing equations are incompatible.

An isolated control, ``joined-lower-direction-elimination-20261115``,
uses the already assembled raw lower Hall/Pedersen block to remove
this lower work from the saved direction. For raw scalar coordinates
``C x`` and raw work matrix ``A``, it solves
``A delta = -C^-T work_lower`` and adds ``C^-1 delta`` to the lower
potential amplitudes. No FAC, sheet or upper coefficient changes.
The relative linear-solve residual is ``4.42e-10`` for this correction;
the largest diagonally normalized error is ``6.18e-22`` in audit
units. Factorization and path observation take 39 seconds in total.

This is a candidate block-elimination step, NOT a new equilibrium:
its current-test cross-work must still be evaluated and solved.
Two additional tests exercise the same elimination against the actual
source-work implementation, with inverse degrees three and seven,
refined/nonorthogonal scalar coordinates and the nonsymmetric Hall
law. They verify cancellation of lower work and explicitly check that
current-mode work changes. The running solve and its source hashes
remain unchanged; no control is silently substituted into its history.

The second saved iterate also stagnates: its source-work residual is
``3.034581e-10``. The maximum closed/cap ribbons are 65.1677/60.2004
microvolts, with lower closed/cap/crossing loops
60.7555/30.3766/41.0198 microvolts. These are still saved electric-field
observations, not the pending independent magnetic checks.

The mathematical scope of these diagnostics is now stated explicitly
in ``igrf_validation.rst``: surface Faraday and compatible endpoint
one-forms are both necessary for full steady Faraday. No displacement
current or additional imposed boundary data enters either check.
Thirteen focused tests pass, including full Cartesian manufactured
Faraday, field-line covector matching and a counterexample where a
current work row hides nonzero surface and mapping defects by
cancellation. These tests verify the contracts, not the unfinished
IGRF solution. Documentation builds with warnings treated as errors.

The first independent-lower-action control stopped before accepting a
candidate: its cached-matrix quadratic power differed from direct
``K dot E`` sampling by up to ``5.36e-6`` relatively. The failure and
executed source are retained in
``joined-independent-lower-actions-failure-20261115.json``. This is a
comparison of a small homogeneous correction's power, not a measured
relative error of the full IGRF solution. No current run was changed.

``joined-lower-power-conditioning-20261115.json`` examines the saved
single-right-hand-side correction in the same direction. The absolute
terms of ``x.T A x`` sum to ``3.51e-12``, while the result is about
``5.26e-23``: cancellation amplifies relative arithmetic errors by
``6.68e10``. Machine epsilon times that absolute sum is
``7.80e-28``, compared with the failed two-direction control's maximum
absolute discrepancy ``2.82e-28``. This establishes strong sensitivity
to matrix arithmetic, not that every discrepancy must be roundoff.

The replacement control, ``joined-direct-lower-actions-20261115``,
integrates all lower work moments from the fields before contracting
the coordinate map. The cached matrix only proposes corrections;
it no longer supplies their measured work. All current cross terms
and the original power-identity check remain. Complete expensive
actions are saved before testing the identity. Its small dipole
controls match the full source-work calculation at inverse degrees
three and seven. The completed real IGRF control passes the direct
power identity within ``4.0e-14`` relatively, without relaxing its
tolerance. The old matrix/direct lower-work vector difference is only
``6.2e-10`` in the recorded diagonally scaled norm; the relative
quadratic-power error is much larger because of cancellation.

Allowing the two lower corrections independently reduces the full
retained work norm to 0.897706 of the seed. It does not improve the
electric checks: the largest closed/cap ribbons change from
65.1682/60.1938 to 65.9888/77.1692 microvolts. The lower closed/cap
loops change from 60.7490/30.3718 to 61.3922/32.4020 microvolts.
These are linearly combined saved electric fields, not a fresh
total-state magnetic audit. No replacement trajectory is accepted.
The intermediate action arrays are preserved with their source hashes;
only a literal trailing newline escape in the JSON sidecar was repaired,
without changing its data, source record or numerical arrays.

Conditioning is real, but does not explain the seed's whole Faraday error
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Two inexpensive radial-block controls separate coordinate overlap from
physical resolution. ``joined-lower-radial-conditioning-20261115``
expresses the identical spline space on a common knot mesh. Sampled
closed-leg, single-Fourier-order stiffness condition numbers decrease
from about ``1.6e6`` to 17--97 after diagonal equilibration. Cap blocks
also improve. This is an invertible spline-coefficient transformation,
not a change of physical modes, mesh or interface conditions.

``joined-lower-log-conditioning-20261115`` retains the shared traces
and logarithmic functions as well. Those full radial blocks remain
ill-conditioned, around ``1e12``: the smooth space already represents
all but about ``1e-11``--``1e-9`` of a log shape's dissipative energy.
Subtracting its smooth component is an invertible coordinate change;
discarding the remaining logarithmic function is not. The tiny
matrix-derived residual energies need independent integration.
``joined-lower-log-direct-power-20261115`` checks four such zero-order
residual fields directly, with Gauss orders 8, 16 and 24. The 16-to-24
diagonal-power changes are about ``2.17e-7`` for the closed shapes
and ``6.8e-9`` for the cap shapes, versus matrix/direct differences
up to ``1.60e-4``. These are conditioning diagnostics, not a new solve.
The follow-up ``joined-lower-log-native-power-20261115`` repeats the
field calculation on the matrix's identical 192/192/16 integration
rule. It agrees with independent 32/192/32 integration within
``2.13e-9`` relatively, while the matrix discrepancy persists. The
recorded matrix producer, geometry and boundary-law source hashes
match; the transitive scalar implementation also matches the saved
source archive. Thus this discrepancy is in the cancellation-sensitive
matrix arithmetic, not the work quadrature or a changed physical law.

Crucially, ``joined-lower-seed-correction-20261115`` applies the cached
lower inverse to the actual seed work, without changing FACs, sheets,
upper amplitudes or the trial space. Its analytic field correction
changes the tested lower loops by at most 0.034 microvolts. The
roughly 60-microvolt loops and 65-microvolt ribbons remain. Therefore
the known lower numerical equation error is not an adequate explanation
of that physical defect. This conditional check does not eliminate
current/potential coupling or finite-space error as causes, and is not
a fresh independent magnetic audit. The original coupled solver's
third update still has residual ``3.034581e-10`` and barely moves.

Independent steady-voltage control on this same geometry
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``joined-independent-voltage-k32-m36-20261115`` recomputes the
independent electric reference on the identical 32/24/80 geometry,
with unchanged loads and forcing. It has 7,737 voltage coordinates,
32 meridional intervals and Fourier order 36. Its gradient construction
enforces steady Faraday and mapping; neither is counted as an
independent validation success. Current continuity remains a test.

The quadrature-only repeat
``joined-independent-voltage-k32-quadrature-20261115`` changes the
Gauss order/longitude count from 24/224 to 32/288. Exact corner-voltage
differences on the twelve original paths change by at most
``7.20e-9`` V. Direct integration of these gradients differs from the
corner values by at most ``6.58e-10`` V. These comparisons are saved in
``joined-reference-quadrature-paths-20261115.json``; no new magnetic
field evaluation or fitted correction is involved.

The completed 64-interval reference
``joined-independent-voltage-k64-m36-20261115`` has 14,745 voltage
coordinates and retains the 24/224 quadrature. Its largest finite-patch
current defect decreases from ``1.20e-4`` to ``3.14e-5`` of the
perimeter integral of current magnitude, summed over both endpoints.
The largest sampled junction defect decreases from ``3.02e-4`` to
``2.17e-4`` of the sum of absolute endpoint fluxes. These denominators
are not the small net patch current. The largest pointwise current
defect decreases from ``1.88e-3`` to ``5.77e-4`` in its recorded
normalization. Some individual patch/junction checks worsen; two
resolutions do not establish uniform convergence or an exact reference.
The preceding quadrature-only repeat leaves these defects unchanged.

``joined-reference-convergence-paths-20261115.json`` shows why the
reference's own spatial error matters. The 32-to-64 refinement changes
some common endpoint voltages by 0.529743 mV. On one meridional arc,
the old magnetic upper/lower biases against the reference decrease
from 0.586/0.600 mV to 0.056/0.070 mV, without changing either magnetic
field. This part of the apparent disagreement belonged to the coarse
reference, not to its magnetic comparison.

However, on the arc with the worst 0.404644-mV magnetic ribbon, the
reference changes by only 0.001634 mV. There the old lower/upper
biases against the finer reference are -0.282842/+0.121801 mV.
The separately refined, fixed-current boundary controls change them
to +0.005790/-0.023050 mV, and that ribbon to -0.028840 mV.
The maximum ribbon over all four cap paths decreases to 0.060206 mV;
individual smaller ribbons can worsen. The arithmetic, exact input
hashes and every edge are saved in
``joined-reference-boundary-attribution-20261115.json``.
The reference cancels exactly from the ribbon difference; refining it
can change attribution to each endpoint, not the measured physical
ribbon on an unchanged magnetic state.

Thus the dominant defect on the worst arc is not explained by the
independent reference's measured error. Both boundary-potential
refinements move toward that reference without changing the FACs,
loads or geometry. This is evidence for insufficient potential
representation, not yet a converged coupled equilibrium. The
reference differences are measured controls, not rigorous error
bounds, and common endpoint errors must remain separate from the
physical ribbon difference.

The current comparison is now also on this same geometry:
``joined-independent-current-interfaces-20261115.json`` compares the
old magnetic FAC area integrals with perimeter currents from both
voltage references. On the four wider closed patches used by the
ribbon study, magnetic/reference differences are 0.0060--0.0105 A
(0.23--0.54% of the reference currents); the reference refinement
changes them by only ``1.7e-6``--``8.4e-6`` A. The twelve smaller
closed patches have 0.10509 A RMS discrepancy against a 2.41500 A
reference RMS, with ``2.0e-5`` A reference sensitivity. Their largest
errors are localized to the narrow near-separator patches. These
are different physical observables, not interchangeable percentages.

The eight smaller cap patches have 0.13975 A RMS discrepancy but
0.34316 A reference sensitivity, so they cannot yet reliably assign
that error to the magnetic solution. The four interface-crossing
patches include both volume and line-sheet FACs: total currents are
472--998 A, magnetic/reference differences 0.0027--0.0206 A, and
reference-refinement changes 0.0485--0.0635 A. Their reference
perimeter orders 12/24 differ by at most ``2.6e-7`` A. Agreement of
these large sheet-dominated totals does not erase the smaller
closed-region discrepancy.

This observer now exposes volume and sheet contributions separately
and includes the original crossing paths. An analytic spherical
gradient and a discontinuous dipole-sheet field independently check
its signs and flux balance; 92 work/current tests pass. These changes
do not affect the running operator. The unchanged-current boundary
controls cannot fix an amplitude discrepancy by themselves: the
pending coupled solve must be checked against these same current
observables, as well as its physical electric paths.

Closed-current approximation on resolved interior patches
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``joined-independent-current-approximation-20261115`` fits independent
cell currents from both voltage references on this same geometry. The
two hemispheres remain separate observations; only their signed average
is fitted. The original magnetic current's cell RMS error is 0.00214923 A
against a 0.194428 A reference RMS. Reference refinement changes these
cell currents by ``3.19e-8`` A RMS; the remaining hemisphere mismatch
is ``1.12e-5`` A RMS. These are finite interior cells, not interface or
whole-gap acceptance tests.

Blindly raising the fit degree is misleading here. Degrees 24, 32 and
40 all give approximately ``1.1e-5`` A training-cell RMS error, while
the column-scaled QR diagonal ratio falls from ``6.62e-9`` to
``3.88e-16``. Their independent patch integrals become unreliable:
the largest degree-24 discrepancy is 0.02499 A, and the higher-degree
fits are much worse. These are rejected approximation controls, not
improved physical solutions. The cell-average norm does not adequately
constrain the between-edge fields of these larger polynomial spaces.
No singular values, physical modes or interface sources were deleted
to make this experiment appear converged.

The nested control ``joined-current-nested-fit-20261115`` reuses those
same reference integrals and tests degrees 8, 12, 15, 16 and 20. All
give about ``1.087e-5`` A cell RMS error and agree closely on separate
patches. Already at degree eight, the largest held-out discrepancy is
``6.92e-5`` A, compared with 0.0060--0.0105 A for the magnetic solution.
Changing its patch quadrature from order 24 to 48 changes these values
by about ``1e-15`` A. This is an existence witness within the retained
space, not a proposal to truncate the physical model to degree eight.
It is also not an exact reference: hemisphere mismatch, reference
discretization and the untested regions remain explicit qualifications.

``joined-closed-current-span-20261115`` verifies that this is really
the active magnetic trial's space. All 1,825 degree-24/Fourier-36
closed regular modes are present: 1,824 have explicit independent
columns, while the closed constant is recovered from the net-current
coordinates with ``2.55e-16`` residual and unwanted cap/sheet norm.
The 65 logarithmic modes are independent as well. This rules out a
simple lack of local current approximation capacity on these patches.
It does not establish simultaneous accuracy at the interfaces or in
the omitted regions: their errors can influence the interior through
the coupled equations. The coupled solution and its potential/interface
representation still have to be resolved. This result is not a reason
to stop testing balanced global refinement, but it does not support
raising closed FAC degree alone as the next repair.

The first diagnostic attempt exposed a padding bug when embedding a
saved current in a higher-degree diagnostic space. It stopped before
producing a result. The corrected embedding retains both the old
meridional and Fourier coefficients exactly. Regression tests exercise
the command with both axes enlarged, the analytic perimeter/source
identities, and degree-24 cell integrals against separate patch
integration on both legs. The active coupled solver does not import
this diagnostic; its numerical-source hashes remain unchanged.

Lower scalar approximation and a separate surface-equation control
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``joined-lower-polar-envelope-20261115`` evaluates physical Cartesian
degree-one scalars on the actual cap geometry. Their third apex-longitude
Fourier component has a nonzero linear polar slope, about 0.00275 and
0.00291 on the two legs. Apex longitude is not ordinary polar azimuth:
the native ``cos(angle)**m`` envelope is a trial choice, not a smoothness
identity for arbitrary physical fields. The active lower trial has no
separate global SH coordinates to supply the omitted polar behavior.

``joined-lower-cap-coordinate-approximation-20261115`` tests modes one,
two and three of a Cartesian scalar multiplied by ``sin(angle)**4``.
This preserves zero value and slope at the footprint. Keeping identical
physical elements and 30 radial coefficients, angle-coordinate splines
with a linear polar factor reduce the independent third-mode gradient
error from about 5% to ``3.1e-5``--``3.2e-5`` relative. The second mode
also improves. Changing only the polar factor while keeping the sine
coordinate instead worsens the second mode. This is a manufactured
approximation result, not yet a repair of the coupled trajectory.

``lower_surface_closure.py`` provides a separate, conditional test of
the lower equation. It keeps the FACs, sheets, source-current inverse,
tied transmission potential, conductances and geometry unchanged, and
solves for a free scalar in a continuous four-chart spline/Fourier
space. Only its value is shared across chart joins; the weak equation
determines its normal derivative. Its nonsymmetric band solve retains
Hall terms and uses no truncation or regularization. Independent loops
evaluate the physical electric field from the total current, not a
gradient substituted for that field. Interface traces are checked too:
a small matrix residual does not excuse a nonzero electric jump.

The ``joined-lower-surface-k32/k64/k96-m40-20261115`` controls have
11,745, 22,113 and 32,481 scalar coordinates. On identical finite
patches their maximum absolute surface circulations are 1684.4, 146.3
and 41.9 microvolts. Closed-region circulations fall from 131.4 to 56.3
to 4.52 microvolts. The canonical observations are the
``joined-lower-surface-checks-*-knots-20261115`` reports, produced by
``lower_surface_checks.py``. The earlier ad hoc observer split uniform
knots instead of the source and scalar spaces' actual clustered knots.
Correcting that observer preserves the convergence trend and reduces
the largest path-quadrature change, order 12 to 24, below
``3.2e-11`` volts across all six controls. The older observations remain
historical evidence, not the canonical quadrature check. Neither the
scalar solves nor the original coupled operator used that observer.

The closest sampled interface electric
jump also decreases, from 149 to 27.3 to 6.01 nanovolts/metre on the
first leg. These near-interface samples are diagnostics, not a change
in the declared finite-patch acceptance scale.

At 64 intervals and Fourier degree 40, changing work quadrature from
12 to 16 changes the two closed ribbons by less than ``5.8e-11`` volts.
Keeping that order at 16 and raising Fourier degree to 56 instead
changes one ribbon by 3.58 microvolts. This separates work quadrature
from longitude error. The largest circulation remains 146.2 microvolts
and the interface jump is essentially unchanged. Raising the meridional
interval count from 64 to 96 at Fourier degree 56 reduces the largest
loop to 43.3 microvolts; the two ribbons change by 0.129 and 0.155
microvolts. These comparisons support a mainly meridional surface
error, but longitude still matters to the smaller endpoint mismatch.

This simpler conditional space therefore shows surface convergence,
but is not adopted as a complete or optimal replacement. Its closed
field-line ribbon mismatch remains about 23.9 microvolts in the
96-interval, Fourier-degree-56 control: FAC amplitudes have not been
re-solved to impose endpoint
compatibility. The source inverse is held fixed, and no new volume
energy or dynamic calculation is claimed. All reports explicitly mark
full model acceptance as false. Four manufactured scalar-solve tests,
an actual-knot observer regression,
40 related closure/radial-induction tests and four symbolic full-Faraday
identities pass. The original coupled process and its eighteen recorded
numerical dependencies remain untouched.

Closed endpoint compatibility: retained versus omitted current tests
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``joined-lower-surface-current-equations-20261115`` evaluates the
conditional 96-interval, Fourier-degree-56 lower field through an
independent electric Hodge inverse. It also repeats the source-adjoint
current work for the original complete solve. The pure closed-current
rows of that repeated lower work agree exactly with the saved complete
work; those test directions have no upper load or tied potential.
This checks which equations are being compared, not their convergence.

The flux-weighted RMS conjugate voltage is 25.457 microvolts for the
old field and 25.403 microvolts for the conditional scalar field.
These are not the norms of work vectors. The separate Legendre/Fourier
coefficients of flux-weighted voltage, normalized to retain voltage
units, show:

* Retained FAC degrees 0--24 and longitude orders 0--36:
  0.149 to 0.0974 microvolts.
* Radial degrees 25--40 at retained longitude orders:
  23.282 to 23.304 microvolts.
* Longitude orders above 36, through observer radial degree 40:
  5.686 to 5.375 microvolts.

The coefficient-band norm and the physical flux-weighted RMS are
different measures; they must not be silently identified. Nonetheless,
both show that the better free scalar mainly removes rotational
boundary error, not the curl-free endpoint mismatch. The largest
omitted moment is radial degree 25, longitude order 1: precisely the
first radial degree outside the physical current trial.

``joined-lower-surface-ribbon-spectrum-20261115`` verifies this on the
actual two closed ribbons, not only in a global norm. It divides the
flux-weighted expansion by the physical flux before interpreting
endpoint voltage differences. In the common leg-1-minus-leg-0
orientation, the two curl-free ribbon defects are -16.3606 and
+23.9265 microvolts. Retained modes contribute only -0.0390 and
+0.0595 microvolts. Higher radial modes contribute -13.6096 and
+26.1978 microvolts; higher longitude modes contribute -2.7119 and
-2.3311 microvolts. Extending the *observer*, not the physical trial,
from degree 40 through 64, 96 and 128 reduces the unexplained signed
remainder to 0.000202 and 0.000365 microvolts. The rotational path
contributions are independently about -0.00630 and -0.00124 microvolts.
The reconstructed total paths agree with direct physical fields to
about 0.0067 microvolts. These are not exact zero-error certificates.

Thus this remaining closed-ribbon defect is largely outside the
retained current equations, even when the lower surface equation is
better resolved. This is a demonstrated approximation limitation,
not evidence that the full steady Faraday condition is inappropriate.
It also explains why more potential-only refinement cannot close this
particular residual. A balanced re-solve must include the missing FAC
directions and enough boundary-potential freedom to accommodate them;
the current degree-24 iteration cannot establish that convergence.
The conditional control is not itself a coupled equilibrium, and this
attribution does not settle open-line, interface, energy or dynamic
validation.

Exact executed diagnostic sources and the early ribbon-orientation
clarification are preserved separately in
``joined-lower-surface-current-equations-sources-20261115.json``, so
the original numerical reports and their hashes remain unchanged.
The canonical signed ribbon comparison is the spectrum report, not
the earlier opposite-oriented ``ribbon-bands`` control. Forty-six
Hodge, scalar-closure and source-work tests pass, including manufactured
voltages in the first omitted degree/order of the current trial.

``joined-closed-p25-scalar-correction-20261115`` takes the next step:
it adds degree 25 with longitude orders 0--2 (five real FAC modes),
and solves the lower scalar response to each. The resulting physical
current-test equations determine the five amplitudes; no observed
electric ribbon is fitted. The old currents, sheets and upper loads
remain fixed. Current conservation is ``4.35e-19`` relative; the
condensed current block has condition number 2.76, and the eliminated
scalar-work identity agrees to ``6.84e-15`` relative. Its small-system
residual is ``1.26e-16`` relative. These are assembly checks, not
Faraday acceptance. Independent path and retained-equation checks
are recorded separately by ``closed_scalar_checks.py``. Fifty-six
related tests pass, including physical-load equivalence, both Hall
directions, scalar elimination and patch-current orientation.

The completed ``joined-closed-p25-scalar-checks-20261115`` rejects this
five-mode conditional correction as a final repair. The selected
degree-25 voltage-coefficient norm falls from 17.022 microvolts to
``1.65e-5`` microvolts, independently of its small solve matrix. However,
the old retained-degree norm grows from 0.0974 to 10.726 microvolts;
the largest newly disturbed retained component is degree 23, longitude
order 1. The 25--40 tail decreases from 23.304 to 15.830 microvolts,
and physical voltage RMS decreases from 25.403 to 20.311 microvolts.
Neither improvement makes the two fixed ribbons better: their signed
defects change from -16.367/+23.919 to -21.818/+31.806 microvolts.

Surface circulations stay at about 43.337 microvolts, and the maximum
patch-current defect stays at about ``9.6e-9`` in the recorded relative
normalization. Path quadrature orders 12 and 24 agree on the ribbon
changes to below ``1e-12`` volts. Thus the adverse ribbon change is
not a newly introduced surface-curl or current-continuity failure.
It is the consequence of correcting selected current equations while
holding their coupled old amplitudes fixed. The saved observer also
includes the unchanged upper work in every old current row, rather
than checking only the newly solved five equations.

After eliminating the lower scalar, write the old/new current blocks
as :math:`A,C,D,F`. Correcting only the new amplitudes solves
:math:`F\delta\alpha_n=-r_n`, but changes the old residual by
:math:`C\delta\alpha_n`. A complete correction must instead solve
both blocks, or use the equivalent Schur complement
:math:`F-DA^{-1}C`. This is the algebraic reason for a coordinated
current re-solve; it is not an added physical assumption. Repeated
one-sided corrections are not adopted as the final algorithm.

The next control, ``joined-closed-p32-m40-joint-20261115``, therefore
frees all regular closed modes through degree 32/order 40 together.
The free scalar is eliminated on every physical action. The source
inverse and scalar resolutions remain 192/64/degree-7 and
96/56/degree-5 respectively; the shared quadrature splits their actual
knots. ``surface_form.py`` reuses the geometry, evaluation adjoints
and band factors, rather than reassembling identical scalar equations
for each current direction. Cholesky is used for Poisson and general
LU for the nonsymmetric Hall load. No retained closed-current row is
discarded and no observed voltage enters the forcing.

The iterative preconditioner is explicitly approximate: average the
Poisson metric over longitude, omit its shear there, and use a positive
constant reference resistance. This separates small meridional
current-energy blocks for each Fourier pair. The actual operator
still uses the complete metric and spatially varying Hall/Pedersen
tensor. Its exact uniform-isotropic dipole limit, physical adjoints,
cached/streaming equivalence and manufactured coupled-current solution
are covered by nine new tests; 65 related tests pass. This is an
acceleration of the same conditional equations, not regularization
or a modification of their solution. Cap FACs, sheets and upper loads
are not yet released by this control, and their retained work must be
reported by its independent observer before interpreting improvement.

The completed control takes 719 seconds, including 178 seconds of
preparation and roughly 1.05 seconds per operator action. Its cached
current response agrees with the preceding streaming calculation to
``1.46e-10`` relative in source coefficients and ``1.00e-10`` in the
free scalar. The 500-step iteration limit leaves a freshly evaluated
current residual of ``4.90e-8`` relative, above its requested ``1e-8``;
it is not labelled converged to that tolerance. The raw current metric
is poorly conditioned, with the largest approximate mode-block
condition number ``1.47e7``. This concerns numerical coordinates and
preconditioning, not an altered boundary law or a regularization.

The independent ``joined-closed-p32-m40-joint-20261115-checks`` gives:

* Physical flux-weighted closed voltage RMS: 25.403 to 2.788 microvolts.
* Signed fixed ribbons: -16.367/+23.919 to +5.040/-9.191 microvolts.
  Orders 12 and 24 agree to below ``7e-13`` V on the corrected ribbons.
* Largest closed-patch surface circulation: 5.891 to 1.083 microvolts.
  The largest overall circulation remains 43.337 microvolts in a cap.
* Maximum relative patch-current defect: ``9.57e-9``, essentially
  unchanged. Net added current is ``3.4e-18`` relative.

The ``joined-closed-p32-m40-partition-20261115`` record uses the **new**
degree/order cutoffs: the retained voltage-band norm drops from
23.831 microvolts to 8.075 nanovolts. The omitted degree-33--40 norm
increases from 1.760 to 2.145 microvolts, and the omitted longitude norm
from 0.977 to 1.239 microvolts. The largest remaining meridional modes
are degrees 33 and 35. These coefficient-band norms are distinct from
physical flux-weighted RMS; not every unresolved band improved.

Unlike the five-mode-only correction, this joint control improves the
old closed-current equations. But the complete old current-work norm
increases from ``1.087e-14`` to ``6.632e-13`` in its unchanged coordinate
normalization. Partitioning by actual source support attributes this
mainly to the two cap-current families, whose norms become
``4.72e-13`` and ``4.05e-13``, and mixed global currents. Closed-log work
decreases instead. These are existing-coordinate work norms, not
physical voltage errors. The comparison identifies a second coupling
that cannot be held fixed: both endpoint boundaries and all admissible
FAC/sheet families must be re-solved together. Increasing closed
resolution alone would not constitute a final repair.

The reproducible numerical sources are archived in
``joined-closed-current-cached-sources-20261115.tar.gz``. No source used
by the original running coupled solve was changed; all 18 recorded
dependencies were checked. This evidence supports a current-space and
coupled-equation limitation, but does not establish full reconstruction,
energy convergence, dynamics or physical applicability of the model.

``joined-reference-grazing-20261115`` also measures the remaining
polynomial equator displacement: 0.0814 m at the worst of 64 sampled
longitudes. The artificial normal-field zero is at angle ``1.81e-8``.
This precludes treating an unrestricted inverse-load norm as regular;
it is not evidence for a resolved-scale footprint ribbon error. The
path comparison uses tangential gradients without dividing by radial
field. No grazing floor, removed observation region or displaced
physical interface is introduced.

Observer code now preserves the declared inverse degree in both
``steady_reference_comparison.py`` and the older
``steady_closure_check.py`` command. The upper reference comparison
splits quadrature at both scalar spaces' actual physical knots.
These repairs do not alter the running coupled operator; all eighteen
of its recorded numerical-source hashes still match. Seventeen
reference-comparison tests and 105 work/attribution tests pass.
The conditional two-boundary harmonic reconstruction in the main
validation document has an independent symbolic regression; all eight
manufactured-closure tests pass. This is not a singular-solution or
dynamic existence proof.

``joined-refined-solve-20261114`` and its independent validation have
finished on the corrected 32/24/80 geometry. The fresh work residual
is ``5.50273e-10`` (the requested ``1e-12`` was not reached). The
upper rows alone are ``6.84313e-13`` relative to upper drive work.
The maximum cap ribbon is 0.404644 mV, closed ribbon 0.103799 mV,
lower circulation 0.308754 mV and upper circulation 0.316517 mV.
Current continuity and boundary power pass their recorded checks;
neither establishes dynamic Faraday or full magnetic energy.

``joined-ribbon-attribution-20261115.json`` independently evaluates
the saved degree-seven electric Hodge fields against direct Green
fields on the identical paths. On the worst cap ribbon, in mV,

* curl-free endpoint mismatch: -0.0229882;
* minus the lower rotational contribution: +0.2825902;
* upper rotational contribution: +0.1444225;
* combined reconstruction difference: +0.0006194.

These signed terms reproduce the direct 0.404644 mV defect. The
dominant error there is boundary curl, not curl-free voltage mapping.
The largest sampled normalized cap/closed ribbon defects are 2.815
and 7.340 parts per million of path length times tangential-field RMS.
Small errors relative to the total field do not certify a much smaller
induced response; both absolute and response-scale errors still matter.

The fixed-current upper controls
``joined-upper-closure-20261115.json`` and
``joined-upper-closure-fine-20261115.json`` isolate the cause further.
They retain the exact final FAC/sheet coefficients, geometry, drive,
load law and degree-seven current inverse (192 intervals, Fourier 72).
Only the upper potential solve changes. Independent path quadrature
splits both potential and current knots; orders 8 and 12 agree.

.. list-table:: Maximum absolute upper circulation on four fixed paths
   :header-rows: 1

   * - Potential intervals / Fourier order
     - Work longitude nodes / Gauss order
     - Error (microvolts)
   * - 24 / 36
     - 160 / 12
     - 316.516438
   * - 24 / 36
     - 192 / 18
     - 316.516441
   * - 48 / 36
     - 192 / 18
     - 17.520695
   * - 48 / 48
     - 192 / 18
     - 17.549903
   * - 96 / 36
     - 192 / 18
     - 0.224237
   * - 96 / 48
     - 192 / 18
     - 0.194723

Potential spline degree is five in this table. The electric interface
jump RMS falls from ``1.65e-9`` to ``1.52e-12`` to approximately
``4e-15`` V/m. Original source-inverse and direct Green path voltages
agree within about 11 nanovolts. Re-solving the original block
reproduces its fields; increased work quadrature does not remove the
circulation. Thus these upper errors are demonstrably dominated by
meridional potential approximation, not algebraic tolerance, observed
path integration, or an unavoidable incompatibility of this frozen
upper boundary problem. This does not establish the lower boundary or
the complete coupled problem. Individual ribbon errors need not all
improve when the lower field and FAC amplitudes remain frozen.

``joined-upper-closure-degree7-20261115.json`` tests a higher local
polynomial degree with the same current, drive and geometry. Degree
seven gives maximum upper circulations of 459.988 and 5.298 microvolts
at 24 and 48 intervals. It improves the finer case but worsens the
coarser one; raising degree is not a universal substitute for resolving
the meridional structure. These spaces have different knot continuity
and are not nested. No new coupled state has been adopted from them.

``joined-lower-inverse-20261115.json`` checks the actual degree-seven
lower inverse on all twelve saved lower paths, including crossings.
At 192 intervals, Fourier order 64 and Gauss order 16, its largest
final edge discrepancy against direct Green fields is 0.182113
microvolts. Increasing Gauss order to 24 gives 0.182388 microvolts;
increasing intervals to 288 then gives 0.058760 microvolts. The largest
loop discrepancy falls from 0.186232 to 0.011435 microvolts. These
errors are far below the 308.754-microvolt lower-loop defect. Individual
edge errors are not all monotone. The older degree-three errors below
do not describe this degree-seven solution.

Pointwise accuracy near the separator is a separate limitation.
``joined-lower-interface-localization-20261115.json`` finds peak errors
about 1.8--2.3 metres from the footprint. Over 99.97% of the squared
point-sample response error at 288 intervals lies within one kilometre.
Unweighted response-field errors on crossing paths decrease from up
to 20.3% to 9.17%; path-length-weighted errors decrease from up to
2.67% to 1.15%. These refer to the small final-minus-seed correction,
not the total field, and are not accepted as uniformly accurate.
No near-interface point is excluded from any reported loop or ribbon.
The finite-area/line-integral checks and the pointwise singular-limit
checks must not be conflated. This local inverse error cannot account
for the much larger integrated lower circulation on the saved paths.

``joined-lower-closure-20261115.json`` now completes the same-space,
fixed-current lower solve. Its fresh raw work, transformed back into
the saved coordinates, differs from the coupled audit by ``3.49e-20``
(the work-vector norm is ``1.60e-13``). Its source inverse agrees with
the preceding independently checked inverse to ``4.24e-15`` relative.
The conditional matrix solve reduces the diagonally scaled work norm
from ``9.60e-14`` to ``1.29e-21``. Nevertheless, the largest lower
circulation changes from 308.754 to 326.522 microvolts. Closed-path
errors change in both directions; this is not uniform improvement.

Path orders 12 and 24 agree essentially to rounding on the cap and
closed corrections. On crossing paths their largest difference is
0.00444 microvolts, far below the remaining circulation. The added
current has zero divergence analytically; the largest measured crossing
outflow is ``5.48e-9`` A at order 24. The report openly records an
observer replay: the initial check omitted a singleton field axis.
The saved matrix and correction were retained, the observer repaired,
and unchanged assembly functions verified against their source archive.

Thus tightening the existing lower solve does not remove the measured
defect. The nested refinement ``joined-lower-cap-refined-20261115.json``
has now finished: eight additional knots per cap halve the spacing in
the already refined first quarter of ``sin(angle)``. All old functions,
interface traces and current coefficients remain. The largest cap
circulation falls from 326.522 to 29.539 microvolts. All four cap loops
improve. The largest closed and crossing errors fall too, although some
individual closed and crossing loops worsen. This is an approximation
control, not a uniformly improved coupled trajectory.

``joined-lower-cap-native-20261115.json`` restricts the same newly
assembled work form to the original 16-interval cap splines. All closed
potentials and common traces remain free. The current source, tensor
and work integration are identical; raw-coordinate restriction neither
fits a field nor changes its physics. The native, existing and refined
first-quarter cap spacings are respectively 1/16, 1/32 and 1/64. Their
maximum cap circulations are 1164.477, 326.522 and 29.539 microvolts.
The middle-space re-solve ``joined-lower-cap-middle-20261115.json``
also uses the identical fine work quadrature. Its loops differ from
the preceding same-space solve by at most ``4.09e-11`` V; both source
inverses are bitwise identical. These three nested approximation levels
therefore share one work form, rather than changing representation and
integration together. No second work assembly was needed.

.. list-table:: Fixed-current lower convergence, common work integration
   :header-rows: 1

   * - First-quarter cap spacing
     - Lower coordinates
     - Max cap loop (microvolts)
     - Max closed loop (microvolts)
     - Max crossing loop (microvolts)
   * - 1/16
     - 11663
     - 1164.477
     - 236.215
     - 1390.215
   * - 1/32
     - 12311
     - 326.522
     - 77.976
     - 277.531
   * - 1/64
     - 13607
     - 29.539
     - 59.677
     - 39.975

``joined-boundary-space-isolation-20261115.json`` collects these exact
comparisons and their provenance. Combining the finest conditional lower
field with the independently equilibrated 96-interval upper field gives
a maximum cap ribbon of 60.206 microvolts, versus the original 404.644.
Both fields still use the original current amplitudes. This combined
state is explicitly **not** a coupled equilibrium: changing the
potentials generally changes the FAC-test work. It is evidence that
boundary approximation accounts for a substantial part of the original
ribbon, not permission to omit its remaining current/mapping equations.
The separate order-24 outer-work check has also completed.
``joined-lower-work-quadrature-20261115.json`` evaluates the original
and conditionally corrected fields afresh, without using the saved
matrix. The original scaled work norm is ``9.60028e-14`` at both
orders 16 and 24; after the correction it is ``6.04e-21`` and
``2.35e-20``, respectively. These norms alone are not voltage bounds.
``joined-lower-work-quadrature-sensitivity-20261115.json`` therefore
applies the existing work inverse separately to the remaining order-16
residual and to the order-24-minus-16 work change. Their largest
independent path-circulation changes are respectively 0.00271 and
0.00129 microvolts. This is a linear sensitivity check, not an exact
order-24 re-solve or a rigorous global error estimate. It is nevertheless
far too small to explain the hundreds of microvolts being isolated.

The new correction's knot-split orders 12 and 24 agree to rounding on
cap and closed paths. Their largest crossing-loop difference is
0.00423 microvolts; the largest measured current outflow correction
is ``4.04e-9`` A. Singular points are not displaced or excluded.
Current and boundary-power checks must follow the eventual same
coupled state; full magnetic energy and dynamics remain outstanding.
No result here certifies the complete electric reconstruction in the gap.

Longitude resolution is not the main cause of this large cap error.
``joined-lower-circulation-spectrum-20261115.json`` evaluates the
physical electric field over the complete longitude range of the
failing cap strip and forms

.. math::

   D(v)=e_v(a_1,v)-e_v(a_0,v)
          -\partial_v\int_{a_0}^{a_1}e_a(a,v)\,da.

Integrating ``D`` over a longitude interval gives its actual rectangular
circulation. Derivatives are spectral in the periodic label, not time
differences. Source and potential knots split the meridional integration.
For the same-space corrected worst cap loop, Fourier orders 1--16
contribute -332.112 microvolts, orders 17--40 contribute +5.615
microvolts and orders 41--64 contribute +1.477 microvolts. The constant
contributes -1.688 microvolts. Thus the roughly -327-microvolt defect
is predominantly in already retained longitude modes. Gauss orders
12/24 and 256/512 longitude samples change these loop integrals by
less than ``6e-14`` V. Its 0.186-microvolt difference from the direct
Green loop is consistent with the independently measured current
inverse error. Higher longitude modes still matter once the larger
meridional error is reduced; they must not be silently dropped.
The completed refined-space spectrum
``joined-lower-cap-refined-spectrum-20261115.json`` confirms this:
on that same worst loop, the order-1--16 contribution changes from
-332.112 to +30.232 microvolts, whereas the order-41--64 contribution
stays close to +1.476 microvolts. The observed improvement occurs in
the predicted meridionally underresolved sector, not by filtering the
longitude tail. Its independent path orders again agree.

The appropriate next model calculation must re-equilibrate currents
and both boundary potentials together, using these independently tested
approximation spaces. It must not splice the conditional fields into
the old trajectory, reuse its magnetic energy, or treat a remaining
matrix residual as a Faraday-error bound. Closed-region and interface
errors, the smaller longitude tail, and the separate polar restriction
below remain explicit. The physical equations have not been changed by
any control in this section. A further 124 field-line, work-identity
and mapping tests pass after these controls.

The observer now reads each saved inverse degree explicitly. The
updated diagnostic and physical-work regression selection passes 177
tests; another 145 interface, manufactured-equation and approximation
checks pass. Ruff checking and formatting pass for the changed controls.
The numerical model and its completed states are unchanged.

Why the boundary-only controls answer a different question
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

At steady state Faraday requires zero circulation of the actual electric
field, not merely a small retained matrix residual. For a fixed FAC/sheet
state the lower free potential changes only the divergence-free sheet
current. Its conditional equation is exactly

.. math::

   K = K_0 + \widehat n\times\nabla_S\delta\chi,\qquad
   \int_{S_I}(\widehat n\times\nabla_S v)\cdot
       R\bigl(K_0+\widehat n\times\nabla_S\delta\chi\bigr)\,dS=0.

The full forward Pedersen/Hall tensor ``R`` is retained. No inverse
resistance, division by the radial main field, symmetrization, new FAC,
or fitted electric correction is introduced. Existing tied singular
potentials retain their current-determined residues. Free potential
functions retain the common interface value/slope conditions.

``lower_curl_isolation.py`` first solves this equation in the exact
existing lower space. The physical Green-path fields remain fixed, and
the analytic load change is added by linearity. Knot-split path rules
independently check its circulation and zero net current outflow.
Only after that comparison should additional potential directions be
tested. A same-space improvement would indicate incomplete algebraic
solution; improvement only with added directions would identify a
representation error. A plateau under both controls would require
revisiting quadrature or the allowed interface traces.

Neither lower nor upper conditional equilibration is a coupled solution:
changing either potential generally changes the current-test equations.
Their role is to identify which equation is limiting convergence before
another all-variable solve, not to declare the separately corrected
fields a physical trajectory.

Separate polar-space qualification
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``joined-lower-polar-compatibility-20261115.json`` tests the smooth
Cartesian scalars ``x_i/r`` on the actual lower-sphere chart. With
``rho=cos(angle)``, their limiting polar slopes have a nonvanishing
Fourier-order-three component in geographic apex longitude. Its power
fraction remains approximately ``1.148e-5`` as the angular distance is
halved from 0.004 to 0.001 radians, about 0.34 percent in slope amplitude.
The order-two and constant slope terms decrease with distance, as
expected. This distinguishes a leading chart effect from a finite-distance
Taylor term.

The current lower free-potential family imposes ``rho**m`` for Fourier
order ``m``. It therefore cannot reproduce that order-three leading
linear slope at the pole with any fixed meridional discretization.
The independent voltage reference and the new upper scalar space already
avoid identifying apex longitude with polar azimuth. This is a genuine
lower approximation restriction, not an additional physical regularity
condition. It can cause inefficient radial refinement; it is not yet
attributed as the cause of the observed footprint-adjacent circulation.
No pole value, boundary law, current or running solve is changed by this
control. The measured large lower coefficients are pole-localized and
vanish on the failing paths; direct contribution sums there show only
modest cancellation factors (about 2.2--3.2).

Reproduce with fresh output names::

    validation_dir=docs/validation/igrf_interface_transmission_2026-10-24
    python "$validation_dir/upper_chart_closure.py" \
      --steady "$validation_dir/joined-refined-solve-20261114.npz" \
      --validation "$validation_dir/joined-refined-validation-20261114.json" \
      --rule 24 36 160 12 --rule 24 36 192 18 \
      --rule 48 36 192 18 --rule 96 36 192 18 \
      --output /private/tmp/igrf-upper-closure.json
    python "$validation_dir/boundary_error_budget.py" \
      --endpoint-attribution "$validation_dir/joined-refined-validation-20261114.json" \
      --output /private/tmp/igrf-ribbon-attribution.json
    python "$validation_dir/lower_current_inverse_check.py" \
      --validation "$validation_dir/joined-refined-validation-20261114.json" \
      --rule 192 64 192 16 --rule 192 64 192 24 --rule 288 64 192 24 \
      --output /private/tmp/igrf-lower-source-inverse.json

The upper and lower inverse control CLIs now consume a completed
validation manifest directly, instead of a historical chain of iterate,
preparation and observation adapters. Their previous source is preserved
byte-for-byte in ``joined-refined-active-sources-20261114.tar.gz``.
Numerical boundary laws and the completed coupled solution are unchanged.

Earlier causal picture (before 15 November)
-------------------------------------------

Five findings are established, with different causal implications:

* The original steady residual contains current and potential directions
  outside the retained test spaces. Tightening the retained linear solve
  cannot remove those directions. Expanding currents alone transfers
  error into the potential/boundary-curl sector. These are directions
  in the residual of the **computed field**. Until source integration
  is controlled, they do not prove that the exact physical solution
  needs the same extra degrees: assembly error can excite them too.
* Several attempted potential refinements were numerically misleading.
  Nearly cancelling columns admit fictitious work against a conservative
  electric field. Physical synthesis contradicts their apparent matrix
  stationarity. The exact zero-work identity removes that blow-up in
  controlled, fixed-current tests without changing the physical field.
* The upper current Green integral has a verified geometry-dependent
  quadrature defect. It fails an exact degree-one physical-field test
  on the actual IGRF charts. Geometry-conforming source panels repair
  that test and strongly improve actual-current convergence without
  changing a physical state coordinate. Large cancelling current and
  potential components amplify this defect in the small response.
* The lower source-Poisson inverse is also insufficiently resolved for
  the newer current expansion. At fixed coefficients, its critical
  edge discrepancy against direct Green fields decreases from 94 to
  29 to 12 microvolts as its meridional intervals increase from 192
  to 288 to 384. This is an internal inverse resolution, not another
  physical current or potential degree. Refining the physical state
  alone leaves this approximation error in the operator.
* Independently retraced arcs reveal a cached-geometry derivative error,
  dominated by longitude interpolation on the critical lower arcs.
  It produces repeatable voltage changes of 0.0738 and 0.4675 mV on
  two checked ribbons. Direct-tracer refinement is negligible there.
  Modest geometry refinement removes most of this tangent error without
  adding physical state variables. Retracing the existing field alone
  does not remove its ribbon mismatch; consistent reassembly has not
  yet measured the change in the coupled solution.

These causes are now separated by a fixed-current boundary solve.
Repairing the current integral and re-solving the existing upper
potential block barely changes its largest circulation (0.967 to
0.964 mV). Solving the same boundary equation in one independent
joined-chart scalar space instead reduces both tested circulations
to about 0.003 mV, with a converging electric interface trace. This
is evidence for a remaining potential-space limitation, not evidence
that current quadrature alone fixes the ribbon. The lower boundary
and FAC amplitudes are frozen in this control.

The complete coupled replacement is **not yet verified**. Its large-field
power checks are excellent, but a bilinear check on the small actual
correction reveals a roughly 0.28% disagreement. The independent global
inverse below now accounts for that discrepancy within observer
uncertainty. Replacing only the current evaluation reduces the fixed-state
work disagreement from 0.287% to 0.000631%. This is a stricter test than
either total power or a coordinate residual, and a verified numerical
repair in the observer, not yet a corrected coupled ribbon solution.
No conclusion that the continuum formulation is inconsistent follows
from these representation and numerical errors; neither do these tests
prove that formulation's complete electric reconstruction theorem.

Independent geometry control (14 November)
------------------------------------------

The current source-work re-solve remains unchanged. The completed
``corrected-source-ribbon-geometry-20261114.json`` freezes the seed,
correction 5 and correction 14. It independently traces the same
apex-labelled cap arcs and their transverse variations at both endpoints.
The old source chart is inverted at displaced physical points before
evaluating currents and magnetic traces. Thus coefficients still refer
to the same physical source field, not to a silently changed chart.

This distinction matters even when current continuity passes. The
volume source uses ``j dV = alpha dPhi dX`` along the cached curves,
with the same flux and endpoints in its boundary sources. It can
conserve that transported current while its tangent differs slightly
from the actual IGRF direction used by ideality and the boundary laws.
Current balance alone therefore does not certify geometric accuracy.
The geometry controls also test field alignment and signed flux
against the independent variational trace.

Each endpoint voltage uses the physical boundary electric field, not a
scalar projection. Its exact change is split into
``delta(E).dl + E.delta(dl) + delta(E).delta(dl)``. The load-direction
experiment is separate: it holds currents, field magnitude and affine
drive fixed, replacing only the direction entering the boundary law.
That is a sensitivity test, not a valid replacement divergence-free
background, and it is not added to the retraced voltage.

At frozen correction 14, the sensitive arc at chart longitude 0.7
changes from 0.689109 to 0.762931 mV. Position and tangent contributions
are 0.001438 and 0.072383 mV. At longitude 4.6, the corresponding
change is 0.074877 to 0.542356 mV: position contributes -0.000137 mV,
tangent 0.467616 mV. The other leg changes by at most 0.000569 mV.
These shifts are nearly unchanged between the seed and both corrections.
They cannot explain the observed state-dependent change by themselves.
They also cannot bound the error in a consistently reassembled state.

The lower endpoint displacements reach 0.551/1.226 m, while the upper
ones are millimetric. Tightening the tracer from relative tolerance
``2e-12`` to ``2e-13`` and halving its variation step changes the sampled
endpoints by less than 0.25 micrometres and weighted tangents by less
than ``5.2e-11`` relative. This directly controls tracing/tangent error;
it is not a complete source-field or model uncertainty budget.

``corrected-source-ribbon-geometry-q48-20261114.json`` repeats both
sensitive arcs at source order 48 instead of 32, with identical three
states. The comparison in
``corrected-geometry-source-order-comparison-20261114.json`` finds
endpoint/ribbon voltage changes below ``1.1e-10`` V and changes in the
position contribution below ``1.9e-12`` V. Thus the measured geometric
shift on these arcs is not an unresolved source-quadrature effect at
these orders. This does not certify all other probes or assembly rules.

``corrected-geometry-refinement-20261114.json`` isolates cache accuracy.
Rebuilding orders 24/16 with 56 longitude samples reproduces the saved
error, ruling out a stale cache as its explanation. Increasing longitude
samples to 80 reduces the critical-arc position error from 1.226 m to
0.00640 m and relative surface-tangent error from ``6.03e-6`` to
``4.85e-8``. Increasing orders as well to 32/24 reduces the separate
sampled cap flux error from ``1.71e-5`` to ``4.71e-7``. Geometry
coefficients change; physical FAC/potential state dimensions do not.

The held-field comparison in
``corrected-geometry-tangent-bias-20261114.json`` evaluates candidate
tangents against the same independently observed electric fields.
The largest tangent-only ribbon bias drops from 0.467616 to 0.000364 mV.
This establishes a much more accurate candidate geometry for these
probes, not full uniform convergence or a new solution. Both boundaries,
source inverses and matching work adjoints, separating-sheet traces and
magnetic energy must use the same candidate if it is adopted. Do not
subtract the measured bias, alter only the observer, or overwrite the
running solve's geometry. The remaining physical mismatch must still
be assessed after a consistent solve.

Reproduce the independent controls with new output names (completed
evidence is never overwritten)::

    validation_dir=docs/validation/igrf_interface_transmission_2026-10-24
    python "$validation_dir/ribbon_geometry_check.py" \
      --observation "$validation_dir/corrected-source-step5-observations-20261114.json" \
      --solve-parts "$validation_dir/corrected-source-solve-20261114.parts" \
      --step 14 --workers 2 --source-order 32 \
      --output /private/tmp/igrf-ribbon-geometry.json
    python "$validation_dir/geometry_refinement_check.py" \
      --geometry "$validation_dir/shared-geometry-control.npz" \
      --observations "$validation_dir/corrected-source-step5-observations-20261114.json" \
      --output /private/tmp/igrf-geometry-refinement.json

Keep BLAS threads at one per worker, with the repository validation
dependencies on the Python path. Add ``--source-order 48 --samples
cap-v0-leg0.npz cap-v1-leg0.npz`` to the first command to reproduce
the focused quadrature control (also choose a different output).
The two postprocessing reports include their executed source and input
hashes. The completed regression command is::

    pytest -q tests/test_igrf_ribbon_geometry.py \
      tests/test_igrf_field_line_geometry.py tests/test_igrf_mapping.py \
      --backend numpy --data-source fallback

All 29 tests pass, including an independent IGRF provider comparison,
tilted-dipole geometry, manufactured induction, endpoint relabelling and
the exact voltage-attribution identity. Ruff checks and formatting pass
for both new diagnostics and their tests. No active numerical source
was edited; its recorded source hashes remain unchanged.

Decision before another refinement
----------------------------------

Do not infer a need for more physical modes from an unresolved integral.
First hold the state space, coefficients, boundary laws and source
profiles fixed, repair the source integration, and repeat the complete
upper bilinear check, including the small correction and cross terms.
Use physical fields and source identities, not only a cached Gram
matrix. Only then re-solve the same coupled space and compare the same
boundary circulations and ribbons. An independent total-field check
alone is not sufficient when the response is a small difference.

If a significant discrepancy remains, keep its three possible sources
separate: source-field integration, electric Hodge observation, and
source-work pairing. The manufactured inverse has already falsified
accuracy of the old first component; it does not certify the other two.
Refine the physical trial/test space only after this fixed-space
numerical compatibility test succeeds. Test interfaces and magnetic
energy on the resulting trajectory, not on an earlier history.

What is actually being compared
-------------------------------

At steady state, Faraday and ideality require equal oriented voltages
at the two ends of each ribbon. No displacement-current term or time
difference enters this comparison. For a bounded, mean-free cap-current
test, the particular lower sheet current and upper load are both
curl-free surface fields. If ``E_CF = grad(chi)``, integration by parts
therefore gives, with leg orientation ``s`` and source flux ``rho``,

::

   W_lower =  s * integral(rho * chi_lower)
   W_upper = -s * integral(rho * chi_upper)
   W_total = -s * integral(rho * (chi_upper - chi_lower)).

Rotational electric fields make no contribution to these particular
tests in the continuum. Free magnetic-potential tests supply the
separate boundary-curl equations. An error can move between those
sectors when the coupled solution changes. This bounded-current identity
does not by itself verify singular current/sheet tests or global electric
reconstruction across the separating surfaces.

Conditioning versus omitted tests
---------------------------------

``cap_mapping_stability.py`` changes only diagnostic coordinates. It
orthogonalizes weighted source samples by full-rank QR, without forming
a Gram matrix or discarding any source direction. The largest functional
over each radial block is the norm of its orthonormal moments. Each
number below uses source-flux L2(dmu dv), divided by sqrt(2*pi), and is
expressed in mV. These are not actual ribbon voltages, dissipation norms,
or additive error budgets. Fourier blocks are not mutually orthogonal
under the IGRF flux weight.

The observed state is ``cap-meridional-k4-solve-20261113-joint.npz``.
The tests cover bounded degrees 4 through P, not the original degree
1--3 carrier or the singular residues/sheets.

* P=20, all tested orders 0--24: largest block functional 0.00294558 mV.
* P=24, orders 0--24: largest 0.14098346 mV, at order 1.
* P=20, orders 25--32: largest 0.06878702 mV, at order 25.

Thus nearly dependent retained tests do hide some error, but do not
account for the much larger omitted-block functionals on these tests.
The added meridional directions are significant as well as longitude.
Changing diagnostic quadrature 6 to 10 changes the selected block norms
by at most 1.50e-10 mV; upper Hodge mesh 96 to 128 changes them by at
most 2.42e-6 mV. Source-field sampling remains fixed in these controls.

Reports: ``cap-mapping-stability-all-q6-20261113.json``,
``cap-mapping-stability-q10-20261113.json`` and
``cap-mapping-stability-k96-20261113.json``.

Equation identity, checked on the same state
--------------------------------------------

``cap_work_identity.py`` compares the actual saved work with the scalar
expression above. It recomputes lower source work from the saved lower
electric Hodge potentials, and obtains upper work by subtracting that
from the saved complete action. It separately evaluates the endpoint
scalar integrals using a knot-split flux quadrature and the exact stored
current coordinates.

For the order-zero retained block, the upper identity discrepancy is
0.00294550 mV on leg 1, whereas the lower discrepancy is 1.21e-8 mV.
The actual complete work residual there is 1.23e-7 mV. This localizes
that particular evaluation discrepancy to the upper side; it does not
yet distinguish upper source integration from Hodge reconstruction.

For the retained cosine order-20 block on leg 1, the actual work
functional is 0.00129228 mV and the CF mapping functional is
0.00129094 mV. Their agreement shows a real remaining weak-equation
error which is poorly described by the usual global coordinate residual.
It is still much smaller than the omitted-block functionals above.

Report: ``cap-work-identity-q6-20261113.json``. The first diagnostic
sources are preserved in ``cause-diagnostics-snapshot-20261113.tar.gz``.

The targeted current expansion: intermediate evidence only
----------------------------------------------------------

The running expansion raises bounded cap degree/order 20/24 to 24/32,
including interface residues, sheets and closed logarithmic traces at
order 32. Every existing potential and current remains free.

``observe_steady_iterate.py`` freezes recorded correction coefficients,
combines the driven seed with homogeneous directions, and replays the
upper sample factors. Fixed-load linearity permits the same operation
on lower electric Hodge potentials. It never changes the running state.
Intermediate reconstruction is not a converged solve or direct Green
validation; the optional direct-path checks address the latter.

At the original worst ribbon, the reconstructed CF mismatch decreases
from -0.754233 mV to -0.0184174 mV after correction 1 and -0.0151780 mV
after correction 2. However, the rotational contribution increases.
The largest reconstructed total ribbon mismatch over the four sampled
cap paths is 0.913263 mV initially, 0.661287 mV after correction 1, and
0.736519 mV after correction 2. The algebraic residuals at these
intermediate steps are 9.37e-9 and 2.29e-9, not the final solve target.

Reports: ``cap-current-interim-step1-20261113.json`` and
``cap-current-interim-step2-20261113.json``. These results demonstrate
transfer between the mapping and boundary-curl sectors, not uniform
convergence. No additional space should be adopted simply because
this one component improved.

The retained upper solve is not the limiting error at step 2
------------------------------------------------------------

``upper_potential_equation.py`` holds every current and lower potential
fixed and re-solves the existing 2244 upper-potential equations. It
checks residuals directly against the stored physical sample factors,
not only against their assembled Gram matrix. Three corrections reduce
the residual norm from 2.21e-15 to 2.29e-21, but change the checked
voltages by at most 0.000284433 mV. This is much smaller than the
remaining reconstructed rotational voltage. Tightening this algebraic
block cannot resolve that discrepancy.

Independent global harmonic curl tests on the same upper electric field
give a maximum 0.000475 mV in retained harmonics through degree 36,
versus 0.334073 mV in omitted degrees 37--48, peaking at degree 41,
order 9. The latter changes to only 0.334065 mV after the block solve.
These moments use gradient-L2 normalization; they are not directly
comparable to ribbon voltages or the source-flux norms above. The
samples are fixed at the existing upper quadrature, so this is not an
independent source-quadrature convergence test.

Reports: ``cap-current-interim-step2-upper-control-20261114.json`` and
``cap-current-interim-step2-upper-tests-20261114.json``. Together these
localize a representation limitation outside the upper-potential test
space, rather than a failure to solve its retained block. A nested
potential extension and direct physical-path checks test this diagnosis
next. This does not yet establish that the representation limitation is
the only remaining source of the total Faraday discrepancy.

Direct fields confirm the trade-off
-----------------------------------

Direct Green evaluation of two cap paths at step 2 confirms the Hodge
attribution. On ``cap-v1-leg1`` edge 2, the actual ribbon changes from
-0.911082 to +0.391784 mV, while the upper circulation changes from
-0.175231 to +0.966915 mV and lower circulation from +0.132297 to
+0.581022 mV. On ``cap-v0-leg1``, the upper circulation grows from
+0.017741 to +0.500833 mV. The largest direct-minus-Hodge ribbon
difference on these paths is 0.003587 mV, too small to explain this
transfer. These are intermediate fields, not a converged equilibrium.

The original observer completed both physical evaluations and its
input hash verification, then saved the arrays before its JSON writer
rejected a list of paths. The writer is fixed. The arrays were not
rerun or replaced: ``recover_direct_observation.py`` checks identical
state and lower Hodge arrays, records the tiny upper Hodge arithmetic
difference and re-integrates the named paths. The reproducible recovery
is ``cap-current-interim-step2-direct-recovered-v2-20261114.json``.

Nested upper refinement does not yet establish convergence
----------------------------------------------------------

``upper_nested_control.py`` preserves every old potential column and
adds global harmonic gradients at fixed currents. Its projection is
reorthogonalized in sampled physical work, avoiding the ill-conditioned
conversion to a new raw coordinate basis. No mode is discarded. The
added and old equations are checked against the original sample factors.

At degrees 38, 40 and 44 the largest omitted harmonic curl moment is
0.264802, 0.198769 and 1.443399 mV, respectively (tests through degree
48). The last increase, concentrated at degree 48/order 44, means that
simply increasing global degree does not give uniform convergence.
The largest reconstructed ribbon also grows to 1.118121 mV at degree
44. This is a negative result, not an accepted correction.

``upper_nested_quadrature.py`` evaluates the analytic potential
corrections independently on rules 96/128, 144/192 and 192/256. The
largest curl-moment change in the degree-44 correction is only
1.60e-7 mV. Thus the large high-harmonic response of this correction
is not caused by its work-observation quadrature. The original current
field and its source quadrature remain fixed; this control does not
settle their errors. The current upper interface trace ends at order
36, so a matched extension of harmonics and interface traces is being
tested separately.

Reports: ``cap-current-interim-step2-nested-upper-20261114.json`` and
``cap-current-interim-step2-nested-quadrature-20261114.json``. The
initial nested-control source is archived as
``upper-nested-initial-20261114.tar.gz``.

The joint longitude extension is not a remedy either
----------------------------------------------------

Extending regional longitude together with global harmonics still
leaves regional radial degree 10 fixed. At joint degree/order 38,
40 and 44, the omitted harmonic moments are 0.261822, 0.391321 and
2.410224 mV. The largest reconstructed ribbon at 44 is 1.639878 mV.
This rules out a simple missing-longitude remedy for this fixed-current
control. Report: ``cap-current-interim-step2-nested-upper-interface-20261114.json``.

``upper_radial_tests.py`` instead tests the complete C1 cap traces
``mu^2 P_k(2*mu-1) cos(a)^m cos(m*v)`` and their sine partners, on
each cap separately. They vanish with their gradient at grazing and
introduce no interface jump. Weighted QR tests each entire radial
block, not just potentially cancelling individual moments. Gradient
directions are independently checked by complex-step differentiation.

At radial degrees 10, 16 and 24, the largest gradient-normalized
functionals at step 2 are 0.024457, 0.218460 and 2.473564 mV. The
last two peak at longitude order 2, not beyond the longitude cutoff.
The degree-24 block has scaled condition 451, coordinate reconstruction
error 1.0e-12 and orthogonality error 2.8e-14. This is direct evidence
of missing meridional response, not only a high-longitude tail or a
badly conditioned diagnostic. Report:
``cap-current-interim-step2-upper-radial-20261114.json``.

Degree labels do not describe equivalent approximation spaces. For
ordinary harmonics in a common spherical coordinate system,
``P_l^m(mu)=(1-mu^2)^(m/2) times a polynomial of degree l-m``;
see `DLMF 14.7.8 <https://dlmf.nist.gov/14.7.E8>`_. A rectangular
meridional/longitude tensor space is therefore not resolved merely by
choosing a harmonic degree above each separate cutoff. Independent
cap traces require transmission regularity as well. IGRF chart
longitude is not the geographic harmonic longitude, so this is an
explanatory aligned-geometry argument, not an exact IGRF bandwidth rule
or a sufficient prescription for the final space.

Do not mistake the missing direction for an accepted fix
--------------------------------------------------------

Adding C1 radial degrees 12--24 at orders 0--4, retaining the old
upper space, also fails as a fixed-current remedy. At radial degrees
16, 20 and 24, the largest omitted harmonic curl moment grows to
1.179, 8.632 and 23.051 mV. The added equations are solved accurately,
but the new fields are not uniformly more accurate. Report:
``cap-current-interim-step2-nested-upper-radial-20261114.json``.

The following controls separate several possible explanations:

* The analytic potential corrections satisfy their own zero-curl
  identity to about 1e-7 relative in the tested harmonics. Their very
  large cancelling raw coefficients make arithmetic less favorable,
  but this defect is far too small to explain the electric response.
  Refining observation quadrature from 96/128 to 192/256 changes the
  degree-24 correction's curl moments by at most 4.74e-5 mV, versus
  its roughly 23 mV response. Report:
  ``cap-current-interim-step2-radial-curl-control-20261114.json``.
* A genuinely conservative electric gradient should do no work on
  these potential tests. Using the independently reconstructed CF
  field, its spurious work along the degree-24 correction is only
  0.094% of correction dissipation on the native rule and 0.015% on
  the finer rule. This quadrature leakage cannot account for the
  correction. Report: ``cap-current-interim-step2-radial-cf-work-20261114.json``.
* The bounded-current Green inverse, before the boundary load is
  applied, satisfies ``div_S g=j_n`` and ``curl_S g=0`` with maximum
  gradient-normalized defects about 1.2e-8 and 2.1e-8 relative to its
  L2 norm through harmonic degree 48. Conserved-chart and physical
  IGRF source fluxes give similar results. Recovering currents from
  the factors has forward round-trip error 6.5e-15. This excludes
  a large error in this bounded-current sector on these tests; it
  does not test the separate singular/sheet sector or every higher
  harmonic. Report: ``cap-current-interim-step2-upper-current-integrity-20261114.json``.

A manufactured physical boundary field is recoverable
-----------------------------------------------------

Choose the known C1 magnetic-potential trace
``psi=1e-7 mu^2 P_22(2mu-1) cos(a)^2 sin(2v)`` on cap 1 and zero
on cap 0. Evaluate its physical gradient and full ideal load directly,
then prescribe the negative load as the manufactured drive. The exact
total upper E is zero. The drive is not inferred from the matrix RHS,
and no observed benchmark error defines the test field.

The same nested solver gives relative electric errors 0.19088,
0.053109 and 2.1071e-11 for radial extensions 16, 20 and 24. The
last space contains the exact field. Independent physical paths then
have voltage errors below 1.46e-11 V. Thus the enlarged solver can
recover a known, nonsmooth-but-C1 meridional field, despite its poorly
conditioned raw coordinates. The benchmark failure is not reproduced
by this included-solution control. Report:
``upper-radial-manufactured-20261114.json``.

This is an upper-boundary test with manufactured forcing, not a
manufactured complete IGRF gap or interface-sheet trajectory. It
supports a representation limitation and rules out several simpler
numerical explanations; it does not prove general formulation
compatibility or identify an accepted replacement discretization.

At coupled correction 4, the largest reconstructed ribbon over the
four sampled cap paths is 0.585934 mV, compared with 0.736519 mV at
correction 2. The original worst ribbon's CF part is -0.019738 mV
and its rotational part +0.420655 mV. The state is still changing and
has not met the requested algebraic tolerance. All fixed-current
controls above deliberately use immutable correction 2, not this
newer iterate. Report: ``cap-current-interim-step4-20261114.json``.

Closing the investigation requires
----------------------------------

* Verify the new total fields directly, not just their Hodge components.
* Separate the upper-potential solve error from omitted-potential tests.
* Inspect conditioned current and potential equations on the converged
  expanded state, not only its inherited diagonal residual norm.
* If error shifts to omitted potential tests, compare a matched
  current/potential refinement rather than continuing only one sector.
* Keep geometry, interface compatibility, magnetic energy and dynamic
  validation as explicit outstanding requirements. A steady result
  cannot settle them by itself.

Why the radial extension was misleading: a demonstrated numerical cause
-----------------------------------------------------------------------

The physical correction must satisfy its own stationarity identity.
Writing its sampled load as ``delta_y`` and the original total field
as ``y``, an exact upper least-squares correction satisfies
``delta_y.T @ (y + delta_y) = 0``. Its objective change is consequently
``-||delta_y||^2``. This test is independent of the ordinary coordinate
residual and needs no new current quadrature.

``cap-current-interim-step2-factor-associativity-20261114.json`` compares
two mathematically equivalent evaluations of that same correction:
the stored factors acting on coefficients, and the scalar potential
synthesized before applying the physical boundary law. Their relative
differences are 0.0340%, 0.3649% and 1.9456% for radial degrees
16, 20 and 24. At degree 24:

* The stored-factor dissipation is 1.26067e-19 and its linear work is
  -1.26067e-19: numerical stationarity appears excellent.
* The physical dissipation is 1.26113e-19, but its linear work is only
  -9.15041e-23. The physical objective **increases** by 1.25930e-19.
  More than 99.9% of the driving work seen by the stored-factor
  correction is absent from the reconstructed physical correction.

These are the dimensionless audit's work units, not measured watts.
The numbers establish a failed numerical correction, not a violation
of the physical load's passivity. Repeating the solve with an explicit
physical guard reproduces the failed stationarity and increasing
objective; see ``cap-current-interim-step2-physical-guard-20261114.json``.

The upper coordinate map has entries approaching 1e9. In the refined
correction, raw scalar coefficients of norm 25.2 cancel to a magnetic
gradient of norm 9.10e-10. Changing the order of matrix multiplication
or recomputing the conditioned unit columns exposes the loss of
accuracy. A tiny perturbation of these nearly overlapping columns
can couple to the much larger conservative electric field, producing
spurious work. Rectangular factors avoid squaring conditioning, but
cannot repair inaccurate represented columns. The new regression
``test_small_factor_error_can_fake_stationarity_in_a_cancelling_space``
demonstrates this mechanism without any IGRF geometry or model equation.

Importantly, the original intermediate state's potential has a much
smaller discrepancy: 5.18e-14 relative in the load-factor norm, or
2.34e-10 V in the integrated electric norm. Thus this explains the
failed aggressive enrichment, **not** the original ribbon discrepancy
by itself. It is not grounds to invalidate or discard the running
current-expanded trajectory. It does invalidate interpreting the failed
radial extension as a clean approximation-space convergence experiment.

``upper_nested_control.py`` now evaluates physical corrections and
reports physical stationarity, factor mismatch and objective change.
The previously executed producer is retained in
``upper-nested-before-physical-guard-20261114.tar.gz``. No active coupled
operator, source or boundary law has been changed.

The initial compact-window localization used unsplit native quadrature
and has **not** passed its own integration convergence test. Its large
raw local moments must not be interpreted as physical errors. A split
manufactured test verifies the mathematical identity; that alone does
not validate the native-window numbers. The stationarity and factor
comparisons above use the unchanged original work rule and do not
depend on those compact-window integrals.

Full current sector, including sheets
-------------------------------------

``upper_current_integrity.py --include-base`` retains the original
singular carriers, sheet columns and tied transmission potential in
addition to the bounded extra currents. Their weak divergence includes
the independently integrated sheet-line current. Their weak curl
includes the line source of the prescribed transmission potential;
it is not incorrectly assumed to vanish.

On the seed and frozen correction-2 fields, all these identities agree
within 4.05e-8 relative through harmonic degree 48. Line quadrature
256 to 512 changes moments by at most 2.99e-19 in audit units. Report:
``cap-current-interim-step2-upper-full-current-integrity-20261114.json``.
This closes a hole in the earlier bounded-current check. It does not
prove electric interface compatibility or validate the volume energy.

A controlled remedy confirms conservative-work contamination
------------------------------------------------------------

For a continuous free magnetic-potential trace ``psi`` on the upper
sphere, ``g_test=-n cross grad(psi)`` is divergence-free. Therefore
``integral(g_test dot grad(chi))=0`` for a conservative electric field.
This identity applies to the free-potential equations, not to the FAC
equations, which must retain their curl-free endpoint voltages.

The diagnostic ``--rotational-forcing`` evaluates this zero-work
identity before the poorly conditioned projection: only the independently
reconstructed rotational part enters the free-potential forcing. The
physical total E, currents, prescribed drive and boundary law are
unchanged. No physical field is subtracted from the observed solution.
This remains a fixed-current control with explicit Hodge uncertainty,
not a production fix or an accepted coupled state.

With otherwise identical radial spaces 16, 20 and 24, the maximum curl
moment in the same harmonic observer through degree 48 is 0.3711,
0.2009 and 0.1253 mV, instead of 1.179, 8.632 and 23.051 mV.
Every physical objective change is negative. The degree-24 physical
stationarity discrepancy falls from nearly 100% to 0.122% of correction
dissipation. Source: ``cap-current-interim-step2-conservative-work-control-20261114.json``.

Using Hodge intervals 96 instead of 128 changes the largest moment
by at most 0.000693 mV and path corrections by at most 0.002245 mV.
The uncertainty is small compared with the removed blow-up, but is
not zero; see ``cap-current-interim-step2-conservative-work-k96-20261114.json``.

The same identity also removes the harmonic-extension blow-up. Degrees
38, 40 and 44 give maximum observed curl moments 0.2545, 0.1918 and
0.1242 mV, and each physically decreases the objective. The previous
degree-44 ordinary-factor result was 1.4434 mV. Report:
``cap-current-interim-step2-conservative-harmonic-control-20261114.json``.

This is evidence for a numerical mechanism, not merely a different
basis that happens to fit selected ribbons. Both the original failed
correction and the identity-controlled correction use the same physical
trial space and impedance. Ribbons do not all improve under these
fixed-current corrections: changing a boundary potential also changes
its conservative electric component, so the coupled current/mapping
equations must subsequently be re-solved. No full-convergence claim
is based on the decreasing boundary-curl moments alone.

Finally, applying the identity in the **unchanged** potential space
changes path voltages by at most 0.002116 mV and leaves the omitted
curl maximum at 0.3330 mV. Its minute objective change is not resolved
by the Hodge uncertainty and is not accepted as an improvement.
Report: ``cap-current-interim-step2-retained-identity-control-20261114.json``.
Thus the original residual is not cured merely by evaluating the
retained equations more carefully: missing potential directions are
real. The separate failure to converge when adding those directions
was contaminated by numerical conservative-work leakage. Both issues
must be addressed, rather than attributing everything to one of them.

Complete upper source-work identity
-----------------------------------

``upper_source_work.py`` evaluates all upper rows through
``(g,E)=-(div(g),chi)-(curl(g),eta)``, with
``E=grad(chi)+n cross grad(eta)``. It includes transported volume FAC,
both sheet-line contributions, the full tied transmission potential,
and every free upper potential. It does not drop the conservative
electric field from the current/mapping equations. Constant sources
are removed consistently with the mean-free surface Green inverse.

Independent spherical integrals test signs, leg orientation, current
and potential work, transmission, batched fields and constant gauges.
The complete IGRF source action on the frozen seed and correction-2
states differs from the sampled action by about 4.84e-10 in the actual
solve's normalized work residual. Hodge intervals 96 to 128 change this
action by at most 3.75e-12; knot-split quadrature 6 to 10 changes it by
at most 4.36e-14. These normalizations are not physical voltage errors.
Reports: ``cap-current-interim-step2-upper-source-work-q6-20261114.json``
and ``cap-current-interim-step2-upper-source-work-q10-20261114.json``.

Good total power is insufficient: cross-term control
----------------------------------------------------

The ``--bilinear-controls`` audit separately supplies the homogeneous
potential field, homogeneous current field, their actual correction
between seed and step 2, and the affine drive. It scales each sampled
load to unit norm, without modifying the saved state. The first three
by three work block must agree with the symmetric sampled Gram if
both evaluations resolve the same physical fields. This tests cross
terms and small corrections, not only one quadratic form.

For the large potential/current fields, diagonal work agrees to about
2.1e-10 and their reciprocal cross term to about 9.0e-11. For the
small correction, the diagonal differs by 0.276%, and the largest
reciprocity error is 3.85e-5 in this unit-load normalization. The
symmetric three-field block remains positive. These discrepancies
prevent adopting the complete new action as a validated replacement.
Report: ``cap-current-interim-step2-upper-bilinear-work-20261114.json``.

Increasing the Hodge Fourier order 56 to 60 changes the latter diagonal
discrepancy by only about 1e-14. Interpolation orders 8, 12 and 16 give
0.191%, 0.276% and 0.285%, respectively, while the reciprocal cross-term
discrepancy remains about 3.85e-5. Thus observer interpolation contributes
to the diagonal uncertainty, but does not explain the entire mismatch.
Reports have suffixes ``upper-bilinear-i8``, ``upper-bilinear-m60`` and
``upper-bilinear-i16`` with the same prefix/date.

The full current-identity audit now checks the correction itself, not
only the two large total fields. Its worst tested divergence/curl
defects are 3.01e-4 and 2.47e-4 relative to its current norm, although
the total-field checks remain at roughly 4e-8. This is why a successful
total-field identity check did not certify the small coupled response.
Report: ``cap-current-interim-step2-current-correction-integrity-20261114.json``.

Source contraction versus integration
-------------------------------------

``cap_source_cancellation.py`` contracts the actual Legendre/Fourier
sources before Green integration, using Clenshaw evaluation. The
comparison retains exactly the same current, geometry, Green kernel
and interface assumptions. A separate spherical regression verifies
agreement with integrating unit columns, including both leg signs.

At the first chart pair, changing contraction order on the same
quadrature changes the small current correction by 1.56e-11 relative.
Over sixteen physical points (eight pairs, including both legs),
transverse source quadrature 32 to 48 changes it by 1.93e-6;
order 48 agrees with order 96 to
2.14e-13. Doubling only the far-longitude quadrature makes negligible
difference. Thus these representative points do not explain the 0.28%
work discrepancy. They do not sample the extreme native grazing/polar
nodes; a separate exact-native-node comparison addresses that gap.
Report: ``cap-current-interim-step2-source-cancellation-20261114.json``.

What this says about formulation versus discretization
------------------------------------------------------

For any two magnetic variations with upper loads ``g_i`` and ``g_j``,
the homogeneous upper work is ``integral(g_i dot Z g_j)``. The chosen
``Z`` is symmetric and positive semidefinite, so this work is reciprocal
and dissipative, independently of coordinates or the Galerkin basis.
The Hodge/source expression is the same continuum functional, not an
extra boundary condition. Failure of its reciprocal identity on a
frozen pair therefore identifies a discrepancy between numerical
evaluations before it can say anything about existence of equilibrium.
The lower Hall work is different: its antisymmetric part is physical
and must not be removed by an indiscriminate symmetrization.

A small residual of the cached operator only certifies that operator.
It does not certify its source identities, and a source-based action
is not automatically more accurate merely because its formula exposes
those identities. Current Green reconstruction, electric Hodge
reconstruction and source pairing must resolve the same duality.
Using mutually consistent primal/dual inverses is a principled possible
remedy; projecting away physical fields or symmetrizing a mismatched
matrix by hand is not the proposed fix. Independent Green/field checks
would still have to establish approximation accuracy after such a
discretization change.

This argument distinguishes a numerical compatibility error from an
alleged overdetermination of the physical equations. It is not a proof
of the complete continuum gap reconstruction, nor a reason to stop
checking interfaces, magnetic energy or dynamics.

Located upper-current quadrature defect
---------------------------------------

The exact-native-node audit covers all 96 meridional nodes on two
native longitudes (indices 0 and 24), including both legs. At the
original source rule, direct source-first cap fields agree with cached
columns within 6.14e-14 relative. Thus this comparison does not expose
a stale cache or a wrong cap-column embedding. Report:
``cap-current-interim-step2-native-cap-cancellation-20261114.json``.

Refining source integration from 32/32 to 48/64 changes the bounded
cap correction by only 3.77e-7 relative to that component. However,
its sample-factor norm is 3.94e-7, whereas the **net** correction,
including the other current and potential contributions on these
meridians, has norm 1.77e-11. The component integration change is
0.84% of the net correction. These are load-factor norms, not percent
errors in the whole solution or direct ribbon-voltage norms.

Because integration errors of cancelling components might themselves
cancel, the next control combines **all** volume-current coefficients
before integration. Twelve native chart pairs cover 90.5% of the
squared component quadrature change. On those pairs the full-volume
32/32 versus 96/128 difference is still 0.752% of the complete
two-meridian net-correction norm. The corresponding 48/64 and 64/96
differences are 0.0217% and 0.0100%. The source-rule change on these
pairs contributes about +0.395% to the two-meridian correction power.
Sheet and potential terms are unchanged in this quadrature control.
This is not an extrapolated global power correction. Report:
``cap-current-interim-step2-native-cap-fine-20261114.json``.

Code inspection identifies a specific integration weakness. The lower
scalar-current integrator already uses source panels with comparable
polar radii and rescales their longitude by the local metric. The
upper endpoint-current integrator still calls the flat chart rule.
Its physical source triangles are badly stretched near a pole. Near
grazing, the opposite leg also has a short separation that a single
long source triangle does not resolve efficiently.

``upper_current_rule.py`` implements a controlled remedy: geometrically
split the complete source domain, restore the full longitude period
and Jacobian on every panel, and apply the existing Duffy map in
approximately physical coordinates. It introduces no shifted points,
current cutoff, sheet width, smoothing or new physical degrees of
freedom. Polynomial area moments and periodic moments verify coverage.

An independent manufactured inverse makes the diagnosis unambiguous.
For ``j_r=n dot axis`` on a sphere of radius R, the exact CF surface
current is ``K=R*(axis-n*(n dot axis))/2``. At three near-grazing/polar
points, flat order-16 integration has relative errors 2.58e-4 to
5.12e-4; the graded rule at the **same** order gives 1.1e-14 to
2.8e-14. The regression compares directly with this analytic field,
not an old matrix or a numerical Hodge reconstruction.

Repeating that analytic physical-field test on the actual IGRF charts
(integrating their independently differentiated surface Jacobians)
gives up to 7.38e-5 relative error with the flat order-32 rule near
the pole, versus 5.75e-15 with the graded order-24 rule. On the
near-grazing pair, the graded order-24 errors are below 7.30e-16.
Thus the quadrature issue exists even for a degree-one physical
current: it is not a need for more current or potential degrees.

The manufactured IGRF result is reproducible with
``upper_current_rule.py --geometry shared-geometry-control.npz``;
its saved report is ``upper-graded-manufactured-20261114.json``.

The graded rule also converges on the **actual saved current**, with
all cancelling cap-volume contributions combined before integration.
For the same twelve native chart pairs, the following errors use the
graded 48/96 result as reference and the complete two-meridian
net-correction norm as denominator (not the component norm):

.. list-table:: Same field and nodes; only source integration changes
   :header-rows: 1

   * - Source rule
     - Relative discrepancy
   * - Flat 32/32
     - 7.5232e-3
   * - Flat 48/64
     - 2.1761e-4
   * - Flat 64/96
     - 9.9477e-5
   * - Flat 96/128
     - 8.2901e-7
   * - Graded 24/64
     - 3.6421e-5
   * - Graded 32/64
     - 2.6936e-8

Thus changing graded order 32 to 48 gives an approximately 280,000
times smaller discrepancy than the original flat order-32 error on
these probes. The unweighted actual-current discrepancy similarly
falls from 1.237% to 1.84e-8 relative. This compares vector fields,
not merely their norms. Flat 32/64 reproduces flat 32/32 within
roundoff, so the improvement is not explained by doubling only the
far-longitude order. Reports:
``cap-current-interim-step2-native-cap-graded-20261114.json`` and
``cap-current-interim-step2-native-cap-flat32-long64-20261114.json``.

The rule uses more source panels where the geometry needs them, not
more physical state coordinates or a uniform high-resolution mesh.
Its degree-one analytic test and the actual-current convergence test
are independent: neither is a fit to the measured ribbon residual.

The active coupled job remains unchanged. This locates and repairs a
specific source-integration defect in the isolated numerical primitive.
It does **not** yet quantify the complete global work correction,
remove the separately identified omitted potential/current directions,
or certify the original ribbon error, interfaces, energy and dynamics
on a new coupled trajectory. In particular the 0.395% two-meridian
power change is not the same normalized observable as the earlier
0.28% global source-work discrepancy; their similar scale is not an
identity or a completed error-budget closure.

Independent global attribution of the work discrepancy
------------------------------------------------------

``upper_current_poisson.py`` reconstructs the same upper current from
its declared surface divergence and curl, including both separating
sheet measures and the full tied transmission potential. It reuses
the joined-chart scalar Poisson solver. In audit units,

::

   g = -grad(psi) - n cross grad(eta),
   -Delta psi = div(g),    -Delta eta = curl(g).

Both right-hand sides are mean-free, just as in the spherical Green
inverse; pinning a scalar gauge without removing its constant source
would incorrectly introduce a point return current. The two caps share
one scalar trace and carry the grazing line measure exactly once.
No fitted electric field, load matrix or coupled evolution supplies the
source. An analytic degree-one test and a separate equatorial line
source test verify the signs, both legs and the rotational source.

The magnetic coefficients remain the frozen seed, step 2 and their
difference. Only the inverse used to evaluate their currents changes.
All comparisons use the same complete native boundary quadrature.
The independent inverse's 48, 96, 144, 192, 288, 384 and 576 interval
controls vary numerical reconstruction, not physical model degrees.
The largest run takes about two minutes, not a new coupled solve.

Let ``y=sqrt(W Z) g_native`` denote the complete homogeneous boundary
load, including free potentials, and let ``delta_y`` replace only the
native current by its source-Poisson reconstruction. Then

::

   cross_work_ratio = dot(y, y+delta_y) / dot(y,y),
   power_ratio      = dot(y+delta_y,y+delta_y) / dot(y,y).

The cross work is the quantity measured by the earlier source-work
identity: its test current is given by the sources, while its electric
field comes from the native sampled load. It is not the corrected
quadratic power, nor a local field norm.

For the small correction the independent cross-work ratios at 288,
384 and 576 intervals are 1.00288053, 1.00288183 and 1.00286767.
Increasing the latter Fourier order 56 to 72, longitude quadrature
128 to 160 and per-panel Gauss order 8 to 10 changes this ratio by
only 4.2e-13. The native electric observer, refined to interpolation
24, Fourier order 60 and 192 Hodge intervals, gives 1.00287382.
Their difference, 6.15e-6 of native correction power, is smaller than
the last meridional change in the independent inverse. Thus this
global comparison accounts for essentially the entire earlier 0.28%
work discrepancy within the demonstrated observer uncertainty.

The complete current changes by only about 1e-6 relative for either
large total field, but by 3.01% of the small current difference. Its
load-factor change is 1.35% of the complete small correction, and
the corrected quadratic power increases by 0.592%. These are distinct
norms and bilinear quantities; none is itself a ribbon voltage error.
Reports have suffixes ``upper-poisson``, ``upper-poisson-fine``,
``upper-poisson-reference``, ``upper-poisson-balanced`` and
``upper-bilinear-i24`` with prefix ``cap-current-interim-step2`` and
date ``20261114``.

This identifies a global numerical incompatibility of the native
current evaluation with its sources, not a failure of the selected
boundary work identity. It does not prove that this is the sole cause
of the original ribbon residual, or validate gap dynamics.

Fixed-state repair closes the identified global discrepancy
-----------------------------------------------------------

``upper_source_work.py --reconstructed-current`` takes the saved,
independently reconstructed current and replaces only its evaluated
field in the upper load. All physical coefficients, free potentials,
sheet amplitudes and affine driving data remain unchanged. The audit
then reconstructs the new electric Hodge scalars and repeats the
complete source-work pairing, including cross terms. The sampled
reference is the Gram of the **new** physical fields, not the old
operator applied to those fields.

Using ``upper-poisson-balanced`` as the reconstructed current, the
normalized work mismatch decreases from 2.87382e-3 to 6.30901e-6.
The maximum reciprocal cross-term discrepancy decreases from
3.85719e-5 to 8.17348e-7. The remaining diagonal mismatch is smaller
than the last meridional variation of the independent inverse; it is
not zero or a full convergence claim. The physical upper load law and
its symmetric positive work have not been changed or symmetrized by
hand. Report: ``cap-current-interim-step2-upper-reconstructed-work-20261114``.

There is also a direct bridge to the graded Green repair. On the twelve
previous difficult native chart pairs, retain the native current's
sheet and tied-potential parts and replace only its volume quadrature:

::

   g_graded = g_native + K_volume_flat32 - K_volume_graded48.

The minus sign follows from ``g_CF=-K``. Against the independently
reconstructed current, its area-weighted small-correction error falls
from 2.12384e-2 to 4.66017e-6 relative. Without area weighting it falls
from 2.34596e-2 to 3.43134e-6. Both actual vector fields, not only their
norms, enter this comparison. Thus the global inverse and the local
geometry-conforming Green repair agree; the inverse is not simply
enforcing a different field or a different interface condition.

This comparison is reproducible directly from preserved arrays::

   A = np.load("cap-current-interim-step2-upper-poisson-balanced-20261114.npz")
   B = np.load("cap-current-interim-step2-native-cap-graded-20261114.npz")
   C = np.load("cap-current-interim-step2-native-cap-fine-20261114.npz")
   indices = []
   for label in B["labels"]:
       for leg in (0, 1):
           match = np.flatnonzero(
               (A["labels"][:, :2] == label[:2]).all(axis=1)
               & (A["leg"] == leg)
           )
           assert len(match) == 1
           indices.append(match[0])
   np.testing.assert_array_equal(A["points"][indices], B["points"].reshape(-1, 3))
   old = A["native_current"][indices].reshape(12, 2, 3, 3)
   reference = A["current_k576"][indices].reshape(old.shape)
   repaired = old + C["field_32_32"][..., 3:] - B["field_48_96"][..., 3:]
   for current in (old, repaired):
       error = current - reference
       print(np.sqrt(
           np.einsum("plcf,plcf,pl->f", error, error, B["weights"])
           / np.einsum("plcf,plcf,pl->f", reference, reference, B["weights"])
       ))

The last field is the small correction. The saved JSON companions
contain the checksums verified before performing this calculation.
Neither corrected evaluation has been installed into the running
coupled solve. Its original source fingerprints and checkpoints remain
intact. Applying the shared integration repair, re-solving at fixed
physical resolution and rechecking the same ribbons remain necessary.

The current repair does not remove the missing potential equation
-----------------------------------------------------------------

``upper_potential_equation.py --reconstructed-current`` replaces the
upper current with the verified source-Poisson reconstruction and
re-solves all 2244 existing upper-potential coordinates. It retains
the same physical currents, lower boundary and upper load law. The
algebraic block residual falls from 2.89e-13 to 2.98e-21, but the
omitted degree-41/order-9 curl moment changes only from 0.334 to
0.326 mV. This moment uses gradient normalization, not a path norm.

On the two independently evaluated physical paths, the upper loop
voltages after this block solve are 0.498 and 0.964 mV, compared with
0.501 and 0.967 mV before repair. The original worst ribbon changes
from +0.3918 to +0.3839 mV. Thus the repaired integral does not
explain the entire Faraday discrepancy, and a more accurate solution
of the same finite potential equations is not sufficient. Report:
``cap-current-interim-step2-upper-repaired-block-20261114``.

Solve the boundary equation in one scalar space
-----------------------------------------------

For the same fixed currents, write the upper load as
``g = g_current - n cross grad(U)``. Steady surface Faraday requires
the following weighted scalar Poisson problem:

::

   integral (n cross grad(v)).Z.(n cross grad(U))
     = integral (n cross grad(v)).(Z g_current + drive).

``upper_chart_closure.py`` solves precisely this equation. It reuses
the joined-chart scalar variational solver, with impedance-weighted
gradients, instead of combining nearly overlapping global and regional
columns. One scalar trace joins the two caps; the natural flux balance
supplies their interface equation. Physical field gradients and the
tangential electric jump are checked separately, not assumed from
scalar continuity. A manufactured physical current, together with
spatially varying anisotropic impedance, recovers a known potential
to roundoff without generating its forcing from the assembled matrix.

The prescribed CF/DF current reconstruction is held at 576 meridional
intervals and Fourier order 72. Boundary work is split at both its
knots and the trial potential's knots. The following are signed
closed-loop voltages from the actual load electric field, integrated
on the same two saved paths:

.. list-table:: Independent fixed-current upper closure (microvolts)
   :header-rows: 1

   * - Potential intervals / Fourier order
     - cap-v0-leg1
     - cap-v1-leg1
   * - 48 / 56
     - +709.418
     - -341.383
   * - 64 / 64
     - +63.742
     - -68.197
   * - 96 / 72
     - -59.909
     - +18.773
   * - 144 / 80
     - -10.645
     - +9.399
   * - 192 / 88
     - +2.879
     - -2.906

The tangential electric interface jump decreases from 9.33e-11 to
2.95e-14 V/m across this sequence. The relative free-potential
gradient jump decreases from 4.82e-7 to 5.15e-9. These results
support compatibility of this upper boundary equation and its
interface traces for the fixed current. They do not prove the full
gap reconstruction theorem, or convergence everywhere on the sphere.

Independent path quadrature splits at all current and potential knots.
Its orders 8 and 12 agree within 4e-12 V. The old 144-point paths
agree within 1.3e-9 V on this sequence. Observer path quadrature is
therefore not the source of these remaining microvolt circulations.
The sign changes and the worse first coarse trial are retained; no
monotone pointwise convergence is claimed.

Crossed controls localize this reference's remaining error to its
meridional potential approximation. At 96 intervals, increasing
Fourier order 72 to 88 leaves both circulations unchanged within
3e-11 V. At fixed Fourier order 72, increasing intervals 96 to 192
reduces them from -59.909/+18.773 to +2.879/-2.906 microvolts,
matching the order-88 result within 2e-11 V. At fixed 192/88 space,
raising longitude quadrature 224 to 288 and per-panel Gauss order
10 to 14 changes the two loop voltages by less than 3e-11 V.
These are separate representation and integration controls, not an
inference from varying every resolution together. Reports:
``cap-current-interim-step2-upper-chart-crossed-20261114`` and
``cap-current-interim-step2-upper-chart-quadrature-20261114``.

Reports have prefix ``cap-current-interim-step2-upper-chart-`` and
suffixes ``closure-fine``, ``paths`` and ``closure-reference``, dated
``20261114``. The largest scalar reference uses 68,853 local
spline/Fourier coefficients. This is an independent numerical
reference, not an accepted production state size or a recommendation
to add that many magnetic degrees of freedom. Its two finest solves
take about three minutes together.

Crucially, the lower loop voltages remain 0.316 and 0.581 mV, because
the lower fields were not changed. Correcting only the upper curl
does not force equal endpoint voltages, and some ribbon differences
increase. The coupled current and lower-potential equations must be
re-solved with accurate, compatible boundary operators. No old energy
or dynamic acceptance is inherited by this fixed-current control.

Lower current inversion is a separate limiting numerical scale
--------------------------------------------------------------

The lower physical evaluator already uses ``lower_current_rule``'s
graded polar panels and footprint distances. It does not use the
upper flat rule diagnosed above. The active work action instead
reconstructs lower CF currents and tied DF potentials with
``sheet_current_potentials`` before applying the same forward
Hall/Pedersen law. Its scalar Poisson inversion has its own finite
meridional approximation, separate from the magnetic trial space.

``lower_current_inverse_check.py`` compares that inverse with the
saved direct physical fields at exactly the same seed, step-2 state
and homogeneous difference. Every FAC, sheet, logarithmic lifting,
free potential and boundary law is unchanged. For the complete new
state, the largest signed edge error on the two cap paths is:

.. list-table:: Lower inverse minus direct Green voltage
   :header-rows: 1

   * - Inverse intervals / Fourier / longitudes / Gauss
     - cap-v0-leg1 (microvolts)
     - cap-v1-leg1 (microvolts)
   * - 128 / 48 / 128 / 8
     - -163.950
     - -320.608
   * - 192 / 64 / 256 / 8 (native work rule)
     - +48.206
     - +93.874
   * - 288 / 64 / 256 / 10
     - +15.057
     - +29.464
   * - 384 / 64 / 256 / 10
     - +5.912
     - +11.598

Each maximum occurs on the lower-apex arc, edge 2. The original direct
loop voltages are 315.595 and 581.022 microvolts; the inverse gives
366.057/680.287 at the native rule and 322.090/593.990 at 384 intervals.
Thus the inverse discrepancy is material, but it does not account for
the whole nonzero circulation. Fourier order is fixed in the last
three rows. At 192/64, changing longitude/Gauss quadrature from
160/10 to 256/8 changes these loop voltages by less than 5e-11 V.
The decreasing error is consistent with the cubic inverse's gradient
approximation, not evidence of a new source or boundary condition.

The independent constant-alpha dipole test uses the analytic current
``K=(z_hat-n*n_z)/a**2`` from ``j_r=2*n_z/a**3``. It checks both
caps and both closed charts, net source balance, and the absence of
an invented DF component. Inverse refinement at 8, 16, 32 and 64
intervals converges to that physical field. The test does not obtain
its expected current or forcing from a Poisson matrix.

A smaller observed electric reconstruction error must not be mistaken
for a bound on this inverse error. On step 2 the stored electric Hodge
fields give lower loops 319.103 and 586.708 microvolts, only 3.508
and 5.685 microvolts from direct fields. Yet the current inverse used
before the physical load law differs by 50.462 and 99.265 microvolts
in those same loops. Subsequent electric projection cancels much of
that pointwise error on these paths. Source inversion and electric
reconstruction therefore require separate controls; agreement of
the final reconstructed field alone does not validate both.

Reports are ``cap-current-interim-step2-lower-inverse-20261114`` and
``cap-current-interim-step2-lower-inverse-fine-20261114``. The finer
three-rule comparison takes about 258 seconds. The independent direct
source control then increases Green order 32 to 48 on both critical
arcs without changing their observation points or path quadrature.
The new-state voltages change by only 5.42e-11 and 3.47e-11 V; seed
and homogeneous-correction changes are also below 1.3e-10 V. This
is more than five orders smaller than even the finer inverse's edge
discrepancy. Combined with inverse convergence and the analytic dipole
test, it attributes the observed discrepancy to the finite Poisson
inverse, not the direct Green reference. Report:
``cap-current-interim-step2-lower-direct-q48-20261114``.

The source controls do not increase the number of magnetic state
coordinates. Doubling cubic inverse intervals is a diagnostic, not
an endorsed final solver setting. A higher-order or more efficient
source inverse can be considered once its physical source, sheet and
derivative identities are tested against these preserved fields.
No shared numerical source or running checkpoint is changed by these
audits.

The causal distinction now needed for the coupled repair
--------------------------------------------------------

There are three different finite resolutions in this comparison:

* FAC and free-potential amplitudes define the physical trial space.
* Source inversion evaluates the currents belonging to those amplitudes.
* Electric reconstruction and path quadrature observe the resulting
  boundary fields.

A small solved residual does not bound an error in a fixed inverse,
nor an omitted potential test. Enlarging FACs with the other scales
fixed can therefore transfer error into boundary curl or amplify a
small current-inversion defect. This has been measured on the same
frozen state, not inferred merely from failed convergence histories.
Conversely, one accurate reconstructed voltage can hide compensating
inverse and observation errors. Keep those controls independent.

The next coupled comparison must first control both source inverses,
then change compatible current and potential spaces together. It must
repeat direct boundary, interface and ribbon checks on its own state.
These controls identify concrete numerical causes; they neither
establish a continuum inconsistency nor prove full coupled IGRF
validity. They do not justify a new boundary law, smoothing or a
physical current cutoff.

Shared repair and compact inverse controls, 14 November
-------------------------------------------------------

The old P24/M32/log32 run completed before permission to interrupt it
arrived. Its final work residual is 1.4691e-10 relative to the drive,
above its requested 1e-13 tolerance. Its independent final checks
retain maximum cap-ribbon error 0.5681 mV, lower circulation 0.6043 mV
and upper circulation 0.9857 mV. The recorded power balance is small,
but uses the old work operator. Neither that balance nor these checks
validate the repaired operator or a new dynamic trajectory.

The shared ``endpoint_sheet_current`` now uses ``upper_current_rule``
for upper cap currents. The previously isolated rule has moved into
``scripts/tools/check_igrf_boundary_field.py``; the audit imports it
rather than keeping a second implementation. The regression test
checks the actual shared caller against the independent degree-one
current, including near-grazing and near-polar observations. Lower
Green quadrature and off-sphere volume kernels are unchanged.
On the twelve difficult actual-current probes, the shared rule's
default 32/32 quadrature agrees with the earlier 32/64 control within
1.05e-14 relative for all six source combinations, including the full
small current correction. An additional analytic sectoral-harmonic
test checks the actual shared evaluator through degree/order 32.
Report: ``cap-current-interim-step2-shared-upper-rule-20261114``.

The joined surface Poisson inverse now accepts an explicit spline
degree. Its band assembly, factorized current energy, field gradients
and source-work adjoint use that same degree. Existing cubic records
retain their interpretation; a mismatched Hodge coefficient array is
rejected, not silently read in a different space. No new physical
state coordinates or fitted interface shapes are introduced.

On the same frozen step-2 state, the critical lower-arc errors are:

.. list-table:: Lower current inverse minus direct Green voltage
   :header-rows: 1

   * - Spline degree / intervals
     - cap-v0-leg1 (microvolts)
     - cap-v1-leg1 (microvolts)
   * - 3 / 192 (old native inverse)
     - +48.206
     - +93.874
   * - 3 / 384
     - +5.912
     - +11.598
   * - 5 / 128
     - +6.218
     - +10.877
   * - 7 / 96
     - +0.978
     - +1.082
   * - 7 / 128
     - -2.490
     - -4.390
   * - 7 / 192
     - +0.190
     - +0.328
   * - 7 / 256
     - +0.034
     - +0.022

The seventh-degree runs use Fourier order 64, 160 longitudes and
12-point Gauss quadrature. At 192 intervals, increasing longitude
and Gauss quadrature to 192/16 changes the last two errors to
0.158/0.302 microvolts. This remaining quadrature dependence is small
compared with the old inverse error, but is not zero. Error signs
oscillate with knot placement: the isolated 96-interval result must
not be mistaken for monotonic convergence. The 256-interval path
errors have not been assigned a finer-quadrature uncertainty yet.

The upper source inverse also improves economically. With seventh-
degree splines, 144 to 192 intervals changes the loaded small
correction by 4.77e-7 of its full homogeneous-field load norm. The
192-interval current agrees with the earlier 576-interval cubic
reference to 1.06e-5 relative in the small current correction. Both
retain the same transported FAC and separating-line sources. These
are source-evaluation controls, not a new boundary-loaded solution.

Independent tests cover the analytic constant-alpha dipole, a sphere
harmonic plus a physical line source, exact interface derivative
jumps and current energy, and source-work reciprocity including
Hall-related liftings, logarithmic sources and gauge changes. The
last identity is essential: raising the current-inverse degree while
leaving its work adjoint cubic would introduce another discrepancy.

Evidence: ``cap-current-interim-step2-lower-inverse-p5-20261114``,
``...-lower-inverse-p7-20261114``,
``...-lower-inverse-p7-control-20261114`` and
``...-upper-poisson-p7-20261114``. Their companions record all inputs,
source hashes and arrays. ``pre-operator-repair-sources-20261114``
preserves the previous implementation; ``higher-degree-verified-sources-20261114``
preserves the successful controls. Two earlier source versions needed
by the first degree controls are retained, with verified matching
hashes, in ``lower-higher-degree-source-overrides-20261114``.

The remaining coupled test must use corrected upper currents for
every column, including retained columns. Reusing an old upper
sample factor as the physical operator would retain its integration
error even though the shared evaluator is repaired. Such a factor
may still serve as a numerical preconditioner, provided the physical
residual is independently recomputed. A fresh coupled trajectory and
its direct boundary/ribbon checks remain necessary before attributing
the entire original mismatch to these numerical causes.

``balanced_boundary_work.py`` now refuses to reuse a parent factor
unless the source, trace and load kernels match its provenance.
Omitting ``--parent-factor`` rebuilds every upper column, including
retained coordinates; no old column is silently copied. Tests cover
both an enriched trial and an unchanged trial, as well as rejection
of missing or stale kernel fingerprints. The old recipes remain
historical records, not instructions to combine old physical factors
with the repaired operator.

Corrected same-space source-adjoint solve (14 November)
-------------------------------------------------------

A complete corrected upper-factor rebuild was timed before committing
to it. One of 128 longitude blocks took 325.6 seconds; the immutable
block and manifest are ``corrected-source-upper-20261114.parts``.
At that rate the complete rebuild is several hours. The faster route
does not weaken the source rule or remove any physical coordinate:
it evaluates the upper load through the same source inverse used in
the independent current controls.

For the mean-free joined surface Poisson matrix L, current sources s
give the scalar magnetic potentials by L p=s. Pairing their gradients
with E gives -s.T L^-1 r_E, where r_E contains the direct gradient
and rotated-gradient electric work. Using the same metric, knots,
spline degree, quadrature and interface trace in both solves makes
this exactly the discrete adjoint. Both volume FAC and separating-line
sources remain. Free potential tests pair with E directly, rather
than through an additional projection. No new boundary condition,
state, smoothing, fitted residual or regularization is introduced.

``upper_boundary_work`` implements this calculation. Independent direct
g_test.E quadrature verifies all cross powers, homogeneous reciprocity,
positive power and affine driving on a dipole with free potentials,
cap FACs and separating sheets, at spline degrees three and seven.
The existing analytic source and line-jump tests remain in place.
This identity checks the work implementation; it does not alone bound
its inverse-resolution error or validate the coupled field equations.

``corrected_steady_solve.py`` now starts from the completed 19,824-
coordinate state. All physical coefficients can change. The lower rule
is (192 intervals, Fourier 64, 192 longitudes, Gauss 16); the upper
rule is (192, 72, 160, 12). Both inverses use degree seven. The saved
old bordered factorization is only a preconditioner. Physical actions
are separately checkpointed, and the final total state is re-evaluated
before any independent path check. Controlled nonsymmetric-system
tests cover the affine drive, power, preconditioner independence and
resume after interruption. Numerical sources at launch are preserved
in ``corrected-source-solve-sources-20261114.tar.gz``.

The launched sequence is::

    validation_dir=docs/validation/igrf_interface_transmission_2026-10-24
    python -u "$validation_dir/corrected_steady_solve.py" \
      --steady "$validation_dir/cap-current-p24-m32-log32-solve-20261113-joint.npz" \
      --preparation "$validation_dir/cap-current-p24-m32-log32-20261113.json" \
      --preconditioner "$validation_dir/cap-current-p24-m32-log32-solve-20261113-joint-preconditioner.json" \
      --output "$validation_dir/corrected-source-solve-20261114.json" && \
    python -u "$validation_dir/steady_validation.py" \
      --steady "$validation_dir/corrected-source-solve-20261114.npz" \
      --parent "$validation_dir/cap-current-p24-m32-log32-solve-20261113-joint.npz" \
      --workers 3 --output "$validation_dir/corrected-source-validation-20261114.json"

Use the repository's configured NumPy environment and one BLAS thread
per worker. The solve is running; no corrected boundary/ribbon result
is claimed yet. The chained checks evaluate both states with the
corrected independent Green evaluator. Steady boundary power is not
a replacement for matching dynamic and full magnetic-energy checks.

The actual-IGRF fixed-state control
``corrected-upper-source-factor-v2-20261114`` compares this source
inverse with the freshly rebuilt Green block at longitude index zero.
Potential-only, current-only and total loaded-field relative differences
at 192 intervals are respectively 1.00e-13, 1.27e-10 and 1.33e-10.
The absolute current/total factor differences are 4.96e-16 against
reference norms 3.89e-6/3.73e-6. Changing 144 to 192 intervals changes
the loaded total by 2.56e-16. This is a single-longitude control, not a
global bound or a re-solved ribbon result. It uses the same physical
coordinates, 192 independent Green observation points and exact free
potential traces. A missing chart-Jacobian entry in the first diagnostic
attempt was fixed locally; it did not affect the running solve.

``upper_source_factor_check.py`` reproduces that comparison. The report
records code/input hashes, the exact executed source and all compared
arrays. The focused regression run now passes 380 NumPy tests; its log
is ``corrected-source-regressions-20261114.log``. Ruff passes for the
changed numerical drivers and tests.

Frozen fifth-iterate checks and safe consolidation
---------------------------------------------------

The corrected solve has completed five homogeneous corrections. Its
predicted normalized work residual decreases from 3.02442e-9 to
8.87230e-10. This is not the final independently re-evaluated work
residual. The source/electric arrays of these completed actions are
immutable, checksum-verified checkpoints.

``observe_steady_iterate.py`` was simplified from the historical
factor-based observer to use these source-work checkpoints directly.
It freezes one history row, reproduces the solver's state contraction,
and uses the existing independent physical-path checker. No quadratic
power is reconstructed from a linear combination of powers. Its old
source is preserved in ``pre-source-iterate-observer-20261114.tar.gz``.
The active solver imports neither version, and its numerical-source
hashes were checked unchanged. Regression tests exercise correct
CF/DF ordering, the affine drive, checksum rejection, state shape and
a solver history advancing during observation.

The launched direct comparison is
``corrected-source-step5-observations-20261114``. Its initial
closed-line CF-voltage diagnostic changes from 22.7234 to 24.9301
microvolts RMS. A read-only replay of the same saved Hodge fields on
the four previous cap patch boundaries predicts maximum lower/upper
circulations changing from 0.6033/0.9857 to 0.2722/0.4299 mV, but the
maximum individual cap-edge ribbon changes from 0.5687 to 0.5956 mV
and moves to another path. These are reconstructed-field predictions,
not independent Green results or monotonic physical convergence.
The direct comparison is still running; final-state checks remain
queued after the coupled solve.

Disk space fell to 119 MiB during the calculation. Four temporary
Git packs, identified as garbage by Git and verified not open, were
removed under the user's prior cleanup authorization, recovering
19.4 GiB. Indexed history, source and all numerical evidence remain.
No active Git packing process was found in the subsequent check.
