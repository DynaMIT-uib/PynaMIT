.. _igrf-validation-plan:

Full-model validation plan
==========================

Current acceptance gates
------------------------

The current implementation uses a full magnetic state, not the
historical steady-eliminated scalar dynamics. "Full-state" means that
all FAC, sheet and independent-potential coordinates are retained;
it does **not** mean that every magnetic-energy tail or observation
quadrature is exact. The detailed development record below preserves
earlier attempts and their limitations. An older statement that an
operator was still missing describes that stage, not the current code.

The immediate gate is the :ref:`localized-current switch test
<igrf-validation>`: after re-solving with enlarged currents, does
the independently reconstructed flux rate cancel the imposed voltage
on finite circuits both inside and outside the first trial band?
Separate changes to the trial space, source integration, magnetic
field resolution and observation on the same rate. Only after this
gate should a new steady state and time history be used for the
remaining checks below. An older history cannot certify a new space.

**Current decision:** do not start a validation trajectory. The
:ref:`five-current-pattern re-solve <igrf-five-field-radial-work>`
includes both reconstructed magnetic components and all their
same-component mutual terms. It leaves **9.16 mV RMS** at geographic
poloidal degree 96 and **11.01 mV RMS** at 128 on the same 32 independent
250 km circuits whose required voltage is zero. The older radial spline
missed 91% of a smooth closed FAC's poloidal work; fixing this does not
remove the circuit error. Even freeing three amplitudes from their
work equations leaves at least 7.15 mV RMS if the two base equations
hold. This identifies a limitation of the measured current span, not
an inconsistency of continuum Faraday mapping.
All 5,860 current rows have now been tested on the five-field rate:
the original-equation residual falls sixfold. On the same rate, the
physical circuits give **8.164 mV RMS** at 16 sites. Refining the
independent smooth-current tests from 24/80 to 48/112 (apex cells /
longitude order) changes their result from 4.850 to **8.087 mV RMS**.
Their signed sitewise difference from the physical circuits falls
from 6.277 to **0.269 mV RMS**. That test resolves a nonzero voltage,
not zero. All five tested current spaces have their lowest sampled RMS
around degree 80. From 120 to 128 their independently observed signed
voltages move by only 0.36 mV RMS, while all five still miss zero by at
least 9.73 mV RMS. Recomputing the shared harmonics independently changes
the five-field degree-128 readings by 71 nV RMS. This rules out numerical
replay of the common bands as the cause, not all higher field degrees.
The next residual-selected correction restricted to the original
304 currents changes the separate three-field result from 16.612
to 16.545 mV RMS. Even an arbitrary amplitude on that one correction
cannot reduce the 32 circuits below 14.432 mV.
Two measured adjoints now bound the **unrestricted 304-current
solution** at geographic poloidal degree 96: the 32 circuits must
give at least **13.17 mV RMS**. A second proof using only one shell
to bound the uncertainty gives **13.16 mV**. These bounds do not
apply to higher magnetic degree or to the two directions outside
the 304-current space in the five-field solve. Do not run a validation
trajectory on the assumption that tighter iteration will fix the switch.

Keep the direct voltage test. An :ref:`independent electric-field
control <igrf-known-electric-curl>` recovers the analytic switch work
in a radial benchmark. In IGRF the complete native magnetic observer
recovers a known ideal electric curl to **0.00815 mV RMS** on sixteen
matched paths. Its global energy bound is far too loose to certify
the local voltages on the unknown physical solution.
An independent :ref:`volume-to-boundary work check
<igrf-electric-boundary-volume-work>` reproduces nonzero upper loads
to 0.3 parts per million on the 184- and 193-current solutions. It
also exposes a larger relative error in the interior work of their
small difference. Splitting one panel at the physical FAC knots and
integrating both current components reduces its zero-work residual
from :math:`5.63\times10^{-5}` to :math:`1.48\times10^{-8}` on that
change. On the actual 304-current rate the same panel's observed
toroidal voltage changes by just **0.212 mV RMS** over all 32 sites;
doubling the split order changes it by 0.000066 mV RMS. Even allowing
all 304 amplitudes to readjust, positivity bounds the single-panel
work replacement's native-observer result to **8.118–9.018 mV RMS**.
The :ref:`whole-gap radial control <igrf-whole-gap-radial-control>`
on the same currents and field mesh gives a 12.49 mV RMS initial
voltage sensitivity at 304 currents, not a corrected solution.
Re-solving in four measured directions gives **16.58 mV RMS** on the
fresh toroidal observation, despite an 89-fold drop in the current
equation residual. Even allowing all 304 amplitudes to change, the
measured positive shell energies give a **4.45 mV RMS lower bound**
on the original observer. The lower bound is **4.56 mV** when the
toroidal flux is independently remeasured against every current, and
**4.65 mV** when both flux contributions are remeasured.
All these bounds keep the original poloidal work. Neither toroidal
integration nor its readout alone can explain the discrepancy. The
:download:`common radial rule <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-switch-whole-gap-common-radial-q6.npz>`
has 58 physical intervals and 352 work points. It introduces no new
current amplitudes. Do not adopt its low order as a common accuracy
standard: in the lowest 95.5 km the split 8+6 poloidal rule differs
from 18+18 by 1.40 mV RMS, while the original unsplit 20-node rule
differs by only 0.000182 mV RMS. A further 18+18 to 24+24 check
changes these circuits by 0.825 nV RMS and the magnetic norm of the
field generated by that source region by 0.00126%. Carrying the
repair into the full poloidal energy, including its mutual work with
the other currents, reduces the difference from the native energy
from 344 to 0.040 parts per million on this rate. Directly adding both
remeasured field components gives **8.57 mV RMS** at fixed rate and
**8.54 mV** after a two-direction re-solve. Enlarging this to five
directions gives the result above; neither is an unrestricted re-solve.
Use ``common-radial-rule`` and ``toroidal
--rate-mixtures`` in ``shared_switch_work.py``, then
``sector-radial-work`` in ``apex_current_split.py``; the latter
requires every shell exactly once before reporting a work change.

In the earlier drive-selected release, freeing both
current families with their full mutual work worsens every one of
sixteen held-out 250 km circuits (9.17 to 181.83 mV RMS). The
separate height release already accounts for most of this change.
At eight matched sites the joint release also worsens each circuit
in each direction: 8.81 to 139.00 mV RMS in apex height and 7.76 to
167.33 mV RMS in longitude. The held-out fields' magnetic norms
show little improvement in their coverage by the enlarged trial.
Do not launch a validation trajectory from this enrichment.
The 205-pattern longitude release changes the independent 100 km
P208/T384 result from **−45.27 to +35.08 mV**, not to zero.
The coarse T208 observer would instead give +3.52 mV. Releasing
the dominant fine-height current directions *instead*, from the
same 202-pattern parent, worsens the finer 100 km voltage to
**−162.51 mV** and the independent 500 km voltage to **−58.43 mV**.
Selection by the unsatisfied current equations is not enough.
Remeasuring both parent and longitude-increment fields up to poloidal
degree 160, including cross terms, moves +35.08 to **+37.54 mV**
in a six-field re-solve. It does not remove the discrepancy in this
space or establish what the other amplitudes do on the finer field. See the
:ref:`same-rate comparison <igrf-narrow-footprint-work>`.

The all-amplitude poloidal check now settles one alternative. With
the 100 km geographic observer fixed, adding work from degrees 97–160
gives **−46.39 to −46.22 mV** at 202 currents and **+36.13 to +36.67
mV** at 205 longitude currents (outward-rounded energy bounds). The
observation improves the bound but is not used to set the currents.
Neither this field refinement alone nor the tested toroidal refinement
alone fixes the parent. These are separate finite-space checks, not a
bound on simultaneous refinement or higher degrees.

For comparison, the earlier
:ref:`independent 250 km checks <igrf-202-current-release>` give
**9.17 mV RMS** at 202 patterns, down from 16.91 at 193, 25.62 at
184 and 48.15 at 172 on the fixed drive. The 193-to-202 signed site
change is 16.01 mV RMS; eleven of sixteen sites improve. The two-ring
RMS improves for every combination of the three drives. On the same
rates a remote 100 km circuit moves farther from zero at both tested
angular cutoffs (−21.66 to −45.27 mV at the finer one). An independent
field reconstruction gives the same signed deterioration to 0.009 mV.
Changing the toroidal *work* as well leaves the full 193-pattern
voltage between −21.75 and −21.46 mV on this observer. Allowing all
202 amplitudes to readjust, 30 measured fields bound the new voltage
between **−45.39 and −45.29 mV**. The intervals are disjoint; refining
this work does not remove the regression. The finer-work, finer-observer
two-ring RMS also genuinely improves, from 16.90–17.00 to 9.10–9.13 mV.
The :ref:`signed footprint test <igrf-narrow-footprint-work>` also shows
why the change goes the wrong way: the projected work improves
from +37.31 to +12.32 mV, while the missed footprint work stays
at −58.52 and −57.15 mV. On both solved rates, refining the meridional
and longitude parts of the 100 km *test* together reproduces its
poloidal contribution within 1 mV; refining either alone leaves over
30 mV. This is not a re-solve in the enlarged current space. Both rings separate
their footprints in **apex longitude**; they do not establish convergence
in the other mapping direction.

The wider smooth tests already reproduce the signed remote regression:
with 48 apex cells and order 112 they give −17.08 to −40.66 mV,
against −21.22 to −44.83 mV on the physical footprints. This
motivated the independent 205-pattern free magnetic re-solve above,
with the original boundary law and all old–new magnetic cross terms.

The :ref:`matched two-direction test <igrf-matched-ribbon-directions>`
keeps the midpoint, footprint width and physical separation the
same. On eight sites the longitude circuits improve from **18.25
to 11.87 mV RMS**, but the apex-height circuits give **18.40 to
19.13 mV** on the same rates. In the latter direction the signed
degree-192-to-208 change is 8.82 mV on the new rate and only
0.033 mV on the *difference* of the rates. A reliable change
between solutions is not an equally reliable absolute field. At 193
patterns, changing the poloidal solve from degree 92 to 96 moves the
poloidal height reading by 0.18 mV with the observer fixed; changing
only the observer moves it by 2.06 mV. The
8.82 mV change comes mainly from fields sampled in the lower gap;
refining the current quadrature instead changes just 0.0335 mV.
Its sheet and volume-current contributions partly cancel, so treating
only the sheet more accurately would not fix it. On the first 16 shells
a second field method confirms geographic cutoff sensitivity. The
whole-gap Faraday gate remains open.

For scale, the poloidal and toroidal terms at 193 patterns are
**5.260 and 5.267 V RMS** on the original sixteen longitude circuits. Their signed
sum is 0.32% of their pooled RMS, versus 0.49% at 184. Across
the three-drive span the ratio at 193 is 0.25–0.46%. This measures
how closely two physical terms cancel; the exact residual is zero,
so a relative error to the exact answer is undefined.

An :ref:`independent toroidal reconstruction <igrf-geographic-crossing-current>`
on the same rates gives **25.81 to 16.48 mV RMS**. There is also a
distinct error in the calculation of magnetic work: on six physical
rate directions, the original geographic current quadrature gives
**63.07 mV**, versus **16.63 mV** with finer integration. The main
error is in the mutual work of the original field with the change
in field; the observing circuits and boundary laws are unchanged.
Correcting the work removes this spurious increase, **not** the
remaining Faraday discrepancy. This is not yet a full geographic
re-solve of all 193 amplitudes.

On the 193-pattern rate, a remeasurement of the individual
current equations changes the circuit readings by only 0.019 mV
RMS when returned through the retained solve. Work outside that
trial predicts the signed 184-to-193 change to within 1.76 mV
when the test-current projection includes the additional FACs,
but misses the absolute voltages by 9.44 mV RMS. The projected
tests explain much of the change; they cannot certify Faraday.

Crossing 184, 187, 190 and 193 currents with seven poloidal
degrees leaves the 184-to-193 improvement intact on all three-drive
combinations at every degree. At 193, refining 92 to 96 moves the
signed site readings by 0.45 mV RMS with a fixed observer and
0.94 mV with a degree-matched observer. The remaining matched
residual is 16.91 mV, not the difference between two RMS values.

The :ref:`current-work replay <igrf-local-cell-work>` now separates
two errors on those same circuits. Smooth FAC work predicts the signed
172-to-184 change to 0.304 mV RMS out of 34.245 mV RMS. Its absolute
observation differs from the physical field by about 7 mV on both
solutions. Returning the independently measured retained-equation
defect through the 184-pattern solve changes the result by just
0.021 mV RMS. Neither diagnostic requires a change to the boundary law.
On the eight primary circuits, compact-current work and perimeter
flux agree to 0.013 mV RMS at 184 patterns; both still give about
25.05 mV RMS rather than zero. This independently checks the poloidal
observation, not the shared toroidal field.

The :ref:`finer-field check <igrf-shell-observation-witness>` rules
out the 96-to-128 toroidal work mesh change as the cause of the
25.62 mV residual. After measuring 18 magnetic fields against every
retained current, the **full 184-pattern** fine-mesh RMS on the fixed
drive is enclosed between **25.25 and 26.19 mV**. Over *every* drive
in the three-dimensional input span, the signed voltage vector can
move by at most 6.3% of its native norm. This tests the work mesh,
not arbitrarily finer meshes or a different observing operator.
Changing the source currents under the unchanged boundary laws has a
much larger measured effect. The 184-pattern field bound does **not**
certify the 193-pattern solve. Refining the observing mesh as well
leaves the **184-pattern** interval at 25.25–26.19 mV. On the
unchanged **193-pattern** rate, changing this observer alone moves
the sixteen signed voltages by only 0.00023 mV RMS. This rules
out this observing-mesh increment, not a shared field error or a
change to the work used to solve the 193 currents.

The 193-pattern **work** comparison has now been measured as well.
With both mesh refinements, the 21 measured fields give 17.045 mV
RMS. Bounding the *whole* current space excludes zero on the
sixteen circuits for every nonzero drive mixture. The signed
diagnostic fixed before this comparison drops from 15.716–15.836
to **3.096–7.888 mV** even with that uncertainty. The full
fixed-drive RMS intervals still overlap; neither a uniform
fine-work improvement nor full IGRF validity follows.

Crossing both toroidal work meshes, seven independently rebuilt
poloidal degrees and the two current spaces gives the same signed
diagnostic improvement at **both degrees 92 and 96**, including
the uncertainty outside the measured fields. Below 92 that
comparison is not certified. At degree 64 the compressed field
solve already misses 6.12 mV RMS on the *known* native operator:
a nearly flat compressed trend is not enough to infer convergence.

**Earlier controls.** From the same
96-pattern state (150.86 mV RMS on eight independent 250 km circuits),
adding three unit-FAC responses gives 141.99 mV; adding three responses
from the distributed closed-current equations gives 81.88 mV. Both
are fully free solves; adding both sets gives 80.57 mV. None uses the
circuit voltages to choose the currents. At 96 patterns a blind
prediction agrees with independent fluxes on eight further sites
to 6.71 mV RMS. A separate reconstruction localizes
most of the discrepancy to closed-current equations already available
but not enforced. On the 102-pattern rates these equations predict
76.96 mV on the original eight circuits; their signed disagreement
with the independent field is 6.15 mV RMS. Of the remaining squared
work on smooth FAC densities, 52.2% is present in 67 preselected broad
currents. Enforcing that entire family takes the 96-pattern residual
from **150.86 to 165.06 mV** and the 102-pattern residual from
**80.57 to 79.48 mV**. On the latter comparison the individual
voltages move by 56.78 mV RMS: near-equality of their RMS magnitudes
is not convergence. The six targeted responses improve every drive
combination in the three-drive span, with or without the 67 broad
currents. The broad currents alone do not. On the 169-pattern solution,
curved-FAC work and perimeter flux agree to 0.013 mV RMS site by site
while both still measure about 79.48 mV. This comparison independently
tests the poloidal term; the toroidal load is shared. On the 102-pattern
solution, reassembling and re-solving the retained work equations changes
the site voltages by only 0.014 mV RMS. See the
:ref:`held-out circuit and current comparisons <igrf-broad-current-resolve>`.

A distinct error in the **independent geographic magnetic work** has
also been isolated. Refining source integration changes the measured
fixed-current primary voltages by only 0.016 mV RMS, but matters when
the currents are re-solved: the signed degree-192-to-208 change falls
from 264 to 2.31 mV RMS in a six-direction control. The dominant term
is the mutual work between the parent and the small current change.
The residual does not go to zero. Do not use the original high-degree
geographic Gram to certify the native solve. See the
:ref:`work substitution on fixed physical directions <igrf-toroidal-mutual-work>`.
On the fixed drive of the 169-pattern solve, the independent toroidal
fields differ within their common degree-208 band by less than 0.009%
of the total native field norm on two tested shells. Substituting their work on
the parent and change rates moves the eight-circuit residual from
79.48 to 80.55 mV. This narrows the search; it does not test all shells
or equate a current-circulation check with Faraday.

**Which explanation survived the independent current check?** On both
new free rates, the 67 broad current equations now close. On the
169-pattern rate the other smooth closed-current equations predict
**74.52 mV** on the primary ring; the field measures **79.48 mV**.
Their signed site-by-site difference is **6.18 mV RMS**. Returning
the independently measured *retained* work defect through the solved
magnetic matrix changes the voltages by only **0.014 mV RMS**.
The leading error on these footprints is work on physically allowed
currents outside the trial, not an inaccurate solve of those 67
equations. Orders 9–32 carry 75% of the remaining squared work on
smooth FAC densities for the fixed drive; they are well inside the
order-80 space used to test the rates.
Half a site spacing away the 169-pattern field gives 40.84 mV RMS;
the prediction is 37.79 mV, with 7.44 mV RMS signed disagreement.
There is no evidence here of a uniformly accurate footprint projection.

Generating three new currents from that work, not from the circuits,
and re-solving gives **63.19 → 48.15 mV RMS** on the 16 held-out
circuits at 172 patterns. The primary and offset rings both improve on
the fixed drive. The joint norm improves for every linear combination
of the three drives, but the offset ring alone can worsen by 14%.
Before the solve the old equations and the independent field rows
gave a joint **35.33 mV RMS lower bound** for these particular
patterns. The independent measurement verifies that the unreachable
component did not change (0.00032 mV RMS difference). The original
problem is smaller, not solved. Test more independent closed-current
responses, keeping both physical rings held out, and track the
separate footprint projection error. Do not promote this switch to
a steady-state or trajectory validation yet.

On the 172-pattern rate, returning the measured work defect on all
retained equations through the solve changes the two-ring voltages by
only **0.020 mV RMS**, against 48.15 mV measured. Across 512 longitudes
the projected test voltage improves at 399 sites. See the
:ref:`individual-current replay <igrf-172-current-replay>` for the
shared field assumptions and the distinction between projected and
direct observations.

The :ref:`crossed current and poloidal-field study <igrf-crossed-current-field>`
re-solves four current spaces at seven field degrees. The 169-to-172
improvement persists, but with 172 currents the last degree change
is below 1 mV RMS while the residual remains 48.14 mV. Small changes
in this field component alone do not validate the switch.

Earlier, with twelve free
charge-balanced FACs, enriching the induced current space from 84 to
87 patterns reduces the held-out 100 km voltage from **−124.62 to
−60.64 mV**, not zero. This improvement survives changing the
poloidal solve degree. The 250 km work and independent native circuit
also improve together. Check the wider current family before selecting
another source enrichment: fitting a nearby circuit does not improve
the remote ones. The :ref:`matched study <igrf-87-current-response>`
uses free rates throughout; freezing FAC amplitudes is not another
equilibrium.

For an independent geographic-coverage check, hold the 250 km
control's apex radius and angular separation fixed and select eight
traced-apex longitudes, 0° through 315° in 45° increments. Calibrate
the nominal 250 km footprint with the local metric on the leg-zero
ionosphere at each centre. No longitude, weight or width is selected
from a residual. All supports lie on closed tubes (apex radii 1.278
to 1.423 in Earth radii). Replay the existing control separately;
compare the 84 and 87 rates on all eight reserved footprints, the
fixed drive and the whole three-drive span. This is not an eight-point
test of the upper boundary or evidence for a dynamic trajectory.
The :ref:`completed eight-site test <igrf-held-out-longitude-ring>`
improves at every longitude but still misses zero. Before a trajectory
can qualify, distinguish the residual on the larger current space from
the change obtained by reconstructing the *same rates* on a finer
shell field. The latter control is complete at 96 and 128 intervals:
all eight changes are below 0.0008 mV over the unit-drive span. Keep
these ribbons out of the solve.
Three further charge-balanced FACs are now fixed from the independently
measured fine-current work, not from those circuits. Compare additional
original-current equilibration alone with equilibration plus these FACs.
Re-use the magnetic fields at the same geometry and include every new
mutual term; the two trials must use identical boundary data.
The first equal-size comparison now distinguishes the choices:
original-current refinement improves the independent 100 and 250 km
voltages, but raw finer FACs worsen both. The latter tie a large coarse
density to a small fine one. The :ref:`two free re-solves
<igrf-free-companion-result>` reject both simple fixes: subtracting
the broad companion and admitting it independently. The held-out
500 km voltage exceeds one volt on both. In contrast, the original-
current refinement lowers the eight-site RMS from 44.03 to 8.98 mV.
The complete individual-current audit now shows that the raw fine test
was satisfied by cancelling substantial opposite work on its broad and
fine parts. Both equations now hold independently on the joint solve;
that cancellation cannot explain the remaining discrepancy. Next check
the actual fine currents' magnetic self and mutual work at fixed
source geometry, independently in poloidal degree and meridional shell
resolution. Do not use a better matrix residual, or a better observation
of an old state, to certify a new one.

The two parts of this check are reproducible separately. In the
validation directory, ``green_apex_fields.py --energy-degree 160``
reprojects the same six physical sources; ``apex_current_split.py
shell-fields --field-panels 160`` changes the meridional shell mesh
alone. The ``field-energy`` command combines both complete radial sums
and checks the native block against the actual balanced solve.
On the fixed drive the measured degree-96-to-160 change in fine-current
self-work is only 0.341% of its native total; changing both fields
adds 0.355%. Releasing the parent rates while changing only the
measured six-current block changes the three fixed-drive voltages by
at most 4.15 mV. The remaining question is its coupling to the parent,
not amplification of this measured block correction. The separate
``coupled-poloidal-work`` calculation reconstructs the *whole* parent
rate, the two changes in rate and the independent fine test sources.
Compare their signed mutual work degree by degree; a small change in a
self term or in total energy does not establish a small test-equation
defect. That full poloidal measurement is now complete: on the
balanced rate, degree 96 to 160 changes the fine-test forcing by 0.52%
of its native value in the effective magnetic norm. It is too small
to explain the 250 km discrepancy with the other equations fixed.
These are still tests at the drive switch, not a time history.
For the same physical columns, ``shell-mixtures`` preserves the original
sheet and FAC rates while subtracting the broad companions exactly once.
``coupled-field-balance`` compares both magnetic components on the
same signed equations, keeping the two field resolutions independent.
Report the small released currents' work against the parent and both
total rates, not just a percentage of the whole field's energy.
The :ref:`four-neighbour re-solves <igrf-free-neighbouring-currents>`
already show why passing a locally fitted current equation cannot
replace the remote circuits.

Measure the eight reserved voltages both directly and by applying
fixed circuit rows to the actual physical currents. In the latter
calculation each shell solves for the **test ribbon**; pairing this
field with the source is equal by Poisson reciprocity to the direct
flux, without changing the evolution. A pilot over eight interior
shells reproduces a slice carrying 308 mV within 0.000004 mV. On two
poloidal source intervals the independent row pairing agrees within
0.000001 mV. Complete the entire radial sum and replay the known
rates before interpreting it on new ones.

At 84 patterns, a whole-gap toroidal field refinement (96 to 128
intervals) was tested against every original and added current.
The 250 km undriven equation changed by −0.00021 mV, compared with
its −138.899 mV defect; the native 100 km loop changed by −0.01645 mV.
The 87-pattern solve therefore kept the toroidal field mesh fixed.
At its new rates the peak closed-patch Ampère error falls from 5.62%
on this mesh to 0.217% at 224 intervals on three audit spheres.
A changed-field test
at fixed rates is not itself a refined-field solution. The older
27-pattern bound excludes zero in its own finite equilibrium; it
does not bound the larger one.

There is also a local test of what those current spaces omit. Free
the four original bounded currents displaced either side of the
250 km control in apex height or longitude. Use their measured self
and mutual magnetic work, re-solve all currents, and leave the 250 km
centre and the 100 and 500 km circuits out of this addition. Then
add the central current separately. Its own work must now vanish by
construction; only the remaining independent circuits can show
whether this last addition helps. Compare both steps with the same
geographic observer, signed work, finite-area Ampère contours and
physical drive normalization. No circuit voltage supplies a load.

This localization control is complete on three parents. On the
84-pattern parent the four neighbours take the independent central
error from −139.49 to −51.34 mV, but the 100 km error stays at
−124.28 mV. Adding the central test itself does not fix the 100 km
or 500 km circuit either. The switch gate therefore remains open;
do not treat the now represented centre as independent evidence.

**Earlier controls.** With the toroidal field matched
to the current trial, all four held-out 250 km circuit voltages decrease
as the current longitude order increases from 64 to 72 to 80.
On a fixed 100 km drive the whole-gap comparison attributes +84.24 mV
to truncating the footprint and −0.14 mV to the toroidal fields
differing at the same cutoff. The represented 250 km control instead
retains a +10.67 mV field difference inside that band. Complete the
higher-degree physical-current measurement over all 81 drives.
On the represented control the compact pairs account for almost
all the shared-band difference at three radii; magnetic longitude
refinement resolves it there. Test its integrated self and mutual
work, and check the separately identified poloidal radial-field
error with fixed source sampling. A small net voltage alone is
insufficient.
See the :ref:`signed field comparisons <igrf-ribbon-angular-work>`;
the earlier results below explain the order of these tests.

**Decision for the compact-field re-solve.** Keep the 64, 72 and
80 current trials, both boundary laws, the 81 physical upper drives
and the geographic observer fixed. Add only the magnetic fields
of the five compact FAC pairs missed by the toroidal trial, with
their work against *every* current and separating sheet. Judge the
represented 250 km circuit as a reconstruction control, not an
independent success. Report the four held-out 250 km circuits, both
500 km controls and the 100 km stress test separately. Check the
actual field on finite current enclosures as well as a finer field
reconstructed from the same currents. Compare their defects to the
largest transported current in the corresponding physical region.
If the local magnetic contribution is repaired but independent
voltages or currents stall, separate field, changed rate and signed
interaction before further refinement. Do not change the driving
law, abandon a poorly performing loop, or advance to time integration
on the strength of zero native work on a represented source.

**Outcome:** the three :ref:`compact-field re-solves
<igrf-compact-field-resolve>` are complete. The represented control
improves, but the 100 km independent voltage and the actual-field
current defect on wholly closed patches do not materially improve.
Do not advance to trajectory validation. Distinguish truncation of
the geographic footprint, radial poloidal-field accuracy, and the
meridional representation of magnetic circulation. Compare on the
same drive and rates; rebuilding a better observer alone is not a
change to the physics or to the field used by the solver.

The complete higher-band toroidal measurement on the original rates
now puts most of the **remaining** 100 km error on its new limiting
drive in the poloidal field. The measured 14-to-28-panel radial
improvement on the enriched rates is large at unchanged physical
resolution and current sampling. Assemble that refinement for all
currents, replay the coarse work and independent circuit loads,
then re-solve. Keep the meridional circulation error distinct:
changing the radial poloidal inverse cannot repair the toroidal
circulation. A new steady or time-dependent claim must wait for
both checks on the field actually used.

The radial implementation now has a concrete all-source control:
sum the additional poloidal-field amplitudes over **all 34 source
intervals** at geographic degree 96 and orders 0 and 1 (cosine and
sine). Compare the resulting self/mutual work to direct forward
source harmonics and radial solves. The first two intervals already
show a 38.1% mutual contribution between packets in the three-source
check. Do not interpret even a complete radial integral in this
one angular sector as a new 28-panel trajectory.

**Earlier 24-cell result, before matching longitude order.**
The :ref:`24-cell magnetic re-solves <igrf-bisected-switch-result>`
now distinguish a real missing current contribution from a second,
field-dependent discrepancy. On the original 100 km circuits the
independent defects fell materially, but the larger remote circuit
worsened and is dominated by the poloidal reconstruction. The broad
current and upper-boundary checks pass on these rates. Compare the
two representations of each field at the same degree, and distinguish
changes to the observing integral from changes to the solved field.
The target is the total physical circuit voltage, not either magnetic
component in isolation. All six separately reserved circuits improve
in the solved field between the 12- and 24-cell trials. On the
500 km height-separated circuit the 24-cell geographic defect is
24.77 mV, but only 0.093 mV is present in the solved field on that
drive. Original circuit 10, conversely, retains a 100.5 mV maximum in
the solved field. On three 250 km circuits, the signed high-order
poloidal contributions are 62, 98 and 97 mV on the geographic worst
drives, while the combined low-order voltages are all below 4.2 mV
in magnitude. Extend the *same* bounded, balanced closed-current
family and the toroidal magnetic field together, with unchanged
forcing. Re-evaluate the independent circuits, including those not
used to identify the angular band. A test on fixed rates or a change
to just one magnetic component does not clear this gate.

Two same-rate controls isolate most of the original wide-loop
poloidal discrepancy. Measuring every current at the same radial
and perimeter rule removes an apparent 0.0593 V harmonic tail.
At degree 96, changing just the radial current sampling then moves
the radial Green measurement by 0.0506 V on the original worst
drive, compared with 0.00028 V on changing 14 to 28 radial field
panels at the same source samples. Next integrate the current
within its physical apex intervals, compare two local orders and
check the *signed total* on all drives. Do not combine a fine radial
low-degree measurement with a coarse radial high-degree tail and
call it a converged circuit.

On the 24-cell trial there is also a specific test of the remaining
**solved work**, independent of the geographic observer. At the
withheld 100 km circuit, its +62.86 mV on the common worst drive
splits into +45.52 mV above apex order 64 and +17.33 mV within
those orders but outside the represented height profiles. The
48-cell *test* recovers +17.06 mV of the latter. This motivates
testing a coordinated change of physical current and magnetic field
spaces. First isolate the change of toroidal field on the same radii,
currents and drives. Do not count changing the test, or a first-order
sensitivity, as re-solving the induction equations.

The longitude comparison keeps the geographic poloidal field at
degree 96 and the 24 apex-height cells fixed. It adds orders 65–80
for each of the existing transfer and redistribution profiles (704
currents). The magnetic work is assembled from the same currents,
including the old–old toroidal block: an order-80 toroidal field
changes the work even of an order-64 current. Solve the original
drives with current orders 64, 72 and 80 in this common field.
The old rates, the separately traced circuits, and the 4/8-point
geographic source integrations remain independent controls. Neither
a positive magnetic Gram nor a field change on the old rates is the
outcome of this test.

**Outcome of that comparison.** On the same three 250 km drives the
re-solve reduced the signed solved-field defects from 77/126/122 mV
to 0.24/0.60/5.74 mV. It did not remove the discrepancy between
independent fields. On the 500 km circuit 7, the eight-point observer
gives 93.97 mV, of which 93.75 mV is the difference between the
two poloidal reconstructions on that drive. Circuit 3 also has a
substantial toroidal discrepancy. Keep the re-solved rates and
perimeters fixed, refine the source integration, then compare the
poloidal fields at the same harmonic cutoff before interpreting their
angular tail. Neither a new upper impedance nor another change of
FAC space would isolate these errors.

**Same-rate source test.** On the finest rate, re-integrating the
regular closed FAC in just the first radial interval reduces the
500 km maximum from 93.97 to 1.70 mV. All six physical source types
were measured; the logarithmic current and separating sheets do not
cause this change. On the 100 km circuit the remaining maximum is
115.65 mV. On its maximizing drive the solved voltage is +0.14 mV
and the independent-minus-solved contributions are +15.14 mV
(poloidal) and +100.38 mV (toroidal). Check the angular toroidal
reconstruction on the *same* shell radii and weights before changing
the boundary law or adding current coordinates. A small value on the
wide circuit cannot accept the narrow one.
For the toroidal comparison, first project the *footprint alone*
on an unchanged field; then compare the two reconstructed fields
inside that common band. Retain the signed contributions before
integrating over radius. A footprint energy fraction is not a
bound on relative voltage; the voltage can undergo cancellation.
See the :ref:`same-field and shared-band controls <igrf-ribbon-angular-work>`.
At four shells the dominant shared-band toroidal discrepancy on
circuit 3 is now independently localized to the integration of the
localized cap current, not the lower closure. Replacing those source
rows on the original radial grid for both components reduces the
maximum to 99.58 mV; the change between the two complete cap rules is
below 0.0033 mV on this operator. The completed signed angular
comparison above uses the same gap and directly sampled shell
field. Changing the native toroidal radial rule to the observer's
299 radii changes the narrow-circuit operator by at most 0.351 mV;
the discrepancy cannot be attributed to that radial change. A measurement at
finer radial order using the old cap longitude rule is not by itself
an angular convergence control.

**Reason for the 24-cell experiment.** The :ref:`balanced patch-grid re-solves <igrf-adjacent-apex-pairs>`
preserve the upper checks but do not converge on the held-out lower
voltages. Completing all 383 neutral differences on the grid did not
remedy this. On circuit 3, 1.886 of 1.928 V is already present before
independent field reconstruction. At the same location as the 500 km
circuit 7, halving footprint width to 250 km (circuit 4) gives
0.688 rather than 0.021 V. Do not attribute this solely to observing
an infinitesimal current sheet.

The :ref:`signed work diagnostic <igrf-closed-voltage-spectrum>`
now distinguishes a missing current equation from an observation
error on three held-out drives. The 12-cell test currents satisfy
their native equations within 0.057 µV at all retained apex orders.
The independently evaluated 24-cell profiles expose 0.478, 1.876
and 0.767 V on circuits 2, 3 and 11. A 48-cell *test* differs from
the actual within-band voltage by less than 0.0005 V on each.
These were tests on the earlier rate, not three newly solved fields.
They motivated bisecting the **trial** apex-height cells with both
angular phases, crossing current refinement with solved-field and
independent observer refinement, and repeating the whole circuit set.
Boundary laws, current returns and separating sheets are unchanged.
The represented control is a separate check of
field reconstruction; improving the current equations cannot be
assumed to repair it.

For a controlled re-solve, retain the 3,593-current trial, including
all compact pairs and both separating sheets. Bisect its 12 apex
cells. Keep the existing longitude orders through 64; add the **new**
height profiles at all real phases through orders 16, 32, then 64.
These three nested additions have 396, 780 and 1,548 independent
coordinates relative to the parent periodic radial splines. They
need not be equally independent in the magnetic-energy norm of the
*whole* trial. Check the added energy and its work with the old
currents; do not use a small matrix residual as the acceptance test.
As a control, evaluate the coarse trial on the fine integration
grid before attributing any change to the additional currents.

Reserve six circuits before computing new voltages. Centre all six at
:math:`u=I+(9/16)(R-I),\ v=11\pi/8` in traced apex coordinates.
Use two directions of separation (apex height and apex longitude)
at three leg-zero footprint FWHM values (100, 250, 500 km). For
each direction use a 600 km separation in the linearized leg-zero
surface metric at this centre. This gives total separations of
0.116251 reference radii or 0.106933 radians, respectively. Set the
two footprint widths using the same centre and metric for both
directions. Even the widest height-separated pair has its complete
support between 1.1250 and 1.4552 reference radii, inside the
closed region. These numbers check geometry only; no voltages on
the six paths have been used to choose the trial. Report them
alongside, not instead of, the earlier circuits.

**Earlier periodic trial:** the :ref:`21 crossed periodic-current re-solves
<igrf-periodic-current-switch>` preserve the upper gate and reduce the
three independent 500 km defects to 0.206, 0.238 and 0.116 V. Most of
what remains on those circuits is no longer the work of a missing
closed current. The radial Green comparison and independent source
controls have localized most of the remaining poloidal discrepancy
to radial integration of the 83 original mapped current coordinates.
The toroidal work shows a separate shell-integration error. Re-solving
with each change alone and then together reduces the wide defects to
0.064, 0.029 and 0.025 V. That improvement survives geographic
observation through degree 208 (0.0637, 0.0282, 0.0256 V).
The degree-208 observations now cover all nine closed circuits. The
narrower group does not improve (1.121 to 1.154 V RMS). On the
two 100 km paths the projected current equation accounts for 1.203
of 1.830 V and 1.725 of 1.735 V on the respective worst drives.
Splitting the toroidal work at the observing footprints changes
the signed operator by less than 0.00081 V everywhere. Both a
finite current-space error and a field-reconstruction difference
remain; refining that test quadrature is not the remedy.
Do not change the upper load or accept a time trajectory from the
switch result.

For a further trial, use the represented 250 km path as a control
for magnetic field accuracy and the two 100 km paths as controls
for both field and closed-current accuracy. Keep their physical
locations and the upper drive family fixed. Test the source near
the last apex cell together with its longitude support; select
trial sites independently of the measured loops. A reduction in
the missing test-current energy is diagnostic, not a substitute
for a new magnetic solve and its held-out fluxes.

The source-only screening suggests a smaller crossed trial: retain
the eight uniform apex cells and compare with bisection of the first
and last two cells, at longitude orders 48 and 64. The grids are
nested. Cubic knot insertion gives the *same* prolongation for
the unit-integral densities, their zero-integral redistributions
and their return-sheet primitives; no separate fit of the sheet
is needed. Integrate source support and shell work on the common
fine representation. Change the solved poloidal field as a separate
control and resolve at least the retained longitude order in the
toroidal field. Repeat the signed tests on the same drives; keep
additional shifted footprints out of both the design and the solve.
This is a proposed re-solve, not evidence that its voltage improves.

Fix those four extra observations now, without computing their
voltages: at apex fraction :math:`(u-I)/(R-I)=5/8` use a 250 km
footprint, and at :math:`7/8` use 100 km. At each fraction use apex
longitudes :math:`3\pi/4` and :math:`7\pi/4` with a longitude span
of :math:`\pi/24`. Set widths with the same leg-zero FWHM convention
as the original tests. The traced supports lie strictly inside the
closed region for all four. These supplement, not replace, the
existing paths.

Earlier 25 November decision: the upper-connected switch gate passes on
all five groups on three magnetic re-solves (poloidal degrees 48, 60,
72) and two independent observation cutoffs (144, 176). The separate
closed-circuit check has not passed. Its four withheld loops go
from 3.67 to 5.06 V RMS at zero imposed voltage when the smooth
global closed returns are enlarged; both independent flux observers
see the deterioration. The previously worst drive alone improves.
Do **not** start a trajectory on the strength of that improvement.
The next experiment varied two physically different changes to the closed FAC:
redistribution in apex radius with zero apex integral at every
longitude, and periodic current exchange between longitudes with a
variable apex integral. Test the latter with localized, balanced
returns across the full circle, not just the existing quadrant.
On the remote 250 km loop the current-work split now attributes
6.63 V of the 7.67 V deterioration to **zero-apex-integral**
redistribution, with less than 0.0004 V source-rule change. Give
this component local freedom in both coordinates; treat pure
longitude transfer as a matched control, not the presumed fix.
One reproducible pairing is to use a normalized apex profile
:math:`U_i(u)` and the same periodic longitude return :math:`G_j(v)`:
compare :math:`(U_i-w)G_j'` with :math:`wG_j'`, where
:math:`\int U_i\,du=\int w\,du=1`. The first trial adds strictly
zero apex integral and the second changes that integral. Choose
the sites from a uniform full-circle trial, not from a failed
loop location. Compare equal-size additions before combining them,
on the same unfitted closed and upper-connected paths. Preserve individual
signed fluxes and both of the now-identified fixed drives. A
sharper test source does not itself require pointwise current
accuracy below the stated footprint scale. Widen the lower footprints
at apex radius 1.35 and longitudes 0.7 and 4.6 radians from 250 to
500 km at fixed centre and arc span. Keep both narrower controls;
check the two broader, unfitted paths on the same saved rates at
two independent flux-observation degrees. This test is now complete:
at 4.6 radians the independent maximum on the 500 km loop rises
from 4.79 to 7.85 V, while at 0.7 it stays near 0.38 V. On the
failing wide loop the observation refinement changes the signed
operator by at most 0.082 V on either solve. Keep both wide controls
in the next current-space study; the error is not confined to a
point at a sheet. The work of two independently
integrated boundary gradients already cancels to 0.002% in the
manufactured no-induction limit. That is not a substitute for finding
the resistive steady state and verifying the trajectory from it.

The matched 16-sector control has been re-solved. With 2,042 currents
the remote 500 km loop improves to 4.56 V, but four other withheld
loops still give 4.07 V RMS; all upper-connected groups remain below
0.58% at the finest field pair. The crossed three-by-two comparison
changes the remote loop by less than 0.15 V over all drives, from
the coarsest to the finest pair. Increasing the magnetic field degree
alone has not fixed it. Keep this failure as a baseline.

Distinguish three mechanisms on the same rates: signed changes from
reintegrating the physical sources in the magnetic solve; artificial
upper work acquired by projecting a genuinely unforced closed current
into the finite magnetic space; and the difference between this native
work and the independently reconstructed physical voltage. Choose the
next refinement by this split, not by the error on a fitted circuit.
For a current-space error, the predeclared alternative is a full
periodic longitude basis crossed with apex profiles at orders
16/32/48. Keep the longitude-mean mode for zero-apex-integral
redistributions; a periodic longitude derivative alone omits it.
The base already contains the two real phases of the longitude
transfer through order 16. Reuse those 32 currents; do not append
identical columns and then try to regularize the magnetic solve.
With five cubic profiles, the nested orders therefore propose 165,
357 and 549 additional coordinates, respectively. Add them to the
1,953-current common trial without the 25 older quadrant or 64 newer
sector currents. Keep all four measured combinations of those two
families for comparison. Their band-limited toroidal loads already
lie in the proposed periodic source space, but their complete magnetic
work need not. Do not remove a component of the boundary law.
Resolve at least the same apex-longitude order in the shell field:
the previous order-40
shell is **not** a valid control for an order-48 current. The poloidal
field degree and the geographic observer have distinct coordinates;
check their convergence rather than equating these three numbers.
At fixed periodic-current order, use the already represented 250 km
circuit to monitor field reconstruction separately from coverage of
the new closed currents.

The signed source re-solve and work split are now complete. On the
2,042-current rate the three independent 500 km defects are 4.559,
1.727 and 3.202 V; their native current projections give 4.665,
1.747 and 3.179 V on the same respective drives. The represented
250 km circuit instead gives 1.255 V in geographic flux and zero
native work. Independent upper electric integration changes the four
responses by less than 0.00016 V. Do not interpret this as a failure
of the continuous Faraday equation, or pass on the algebraic balance.
The full-circle comparison is reported in the latest decision above.

For acceptance beyond the original longitude circuits, use the
separately held-out 500 km pair in apex height and the longitude
pair at that same new centre. Fix their footprint and geometry
before looking at their voltages. Passing one direction of mapping
or only two longitudes cannot validate the tangential electric field
on an IGRF trajectory.

Target-band test, 25 November. Keep the entire repaired 676-current
space and the previously identified worst unit drive. In both legs of
band 1 keep the eight original patch centres, boundaries and flux
normalization. Add the tensor products of polynomials orthogonal in
the compact flux density, varying the maximum apex-angle and longitude
degrees **independently** from 2 to 5. The single global neutrality
condition is unchanged; every added product has zero integral.
Re-solve the original space and all sixteen degree combinations.
Re-evaluate the old 24 circuits and sixteen more set aside before the
refinement: two new locations in the target band and two farther
poleward, both legs and both orientations, nominal 500 km footprints
and 1,200 km upper arcs. No observed voltage enters a trial or a solve.

Report the old worst drive fixed across all trials as well as the
maximum over the complete 81-dimensional drive space on each group.
For the latter, compare the absolute voltage defect with the maximum
applied RMS voltage over the same unit-drive family. One explicit
question is whether the defect falls below 1% of that physical
voltage scale **on every group**. This does not imply 1% relative
accuracy on a circuit whose applied voltage is nearly zero, or
replace any time-dependent acceptance test. Independently change
source integration, magnetic field discretization, and measurement
on the same solution. A decrease on the previously identified drive
alone, or unchanged results outside the newly refined space, will
not be counted as global convergence.

Outcome: the two target-band groups meet that voltage scale, but the
three other groups do not. Before another coupled time history,
test the two missing bounded-current trace directions at grazing,
separately from ordinary interior and poleward enrichment. Keep the
same boundary laws, the entire parent space and the five circuit
groups; compare the unenforced magnetic work rows with independent
flux measurements on each new rate. Repeat the magnetic-work
refinement on the re-solved rates, not only their fixed-rate flux.
See the :ref:`quantitative tests <igrf-validation>` for the evidence
behind this choice.

Grazing-trace experiment. Retain those 1,156 currents and cross four
disjoint additions: 192 bounded grazing-trace currents; 192 ordinary
interior currents at the same sites and longitude degrees; 160 more
interior currents to complete the first-band longitude control; and
240 poleward currents in bands 2 and 3. Re-solve all 16 subsets of
these four additions. Also split the first 192 into their value and
slope profiles. Every new meridional trace profile has zero net
integral by construction; no point voltage, observed Faraday error
or smoothing parameter enters its definition. In particular, compare
the two equal-size, 1,348-current trials on the **same** worst drives
of the preceding experiment, as well as the entire 81-dimensional
drive family. Use the same five groups and 1% necessary gate.

Vary separately the poloidal field, its physical source integration
and the toroidal magnetic-work rule **in the solve**. On each saved
rate vary the independent ribbon observation and its source
integration. The native toroidal field must reproduce its independently
computed reciprocal test rows on the common sources. The preserved
parent equations, the unenforced virtual equations, and the physical
finite-footprint measurements remain distinct tests. A trial that
improves the original circuits but degrades a separate group is not
a global validation.

Control the degree-64 inherited closed FAC integral independently of
the compact-cell rule. Compare 48, 96 and 128 meridional nodes in the
poloidal work at fixed degree, radial field and longitude quadrature;
compare 72, 96 and 128 in the independent flux observation on fixed
paths. Check the geographic radial-current moments against the curl of
the magnetic field. A defective direct current integral cannot serve
as an independent reference merely because both magnetic rules agree.

For the final switch comparison add poloidal degrees 49--60 and
61--72 to the same field and re-solve; spherical-harmonic
orthogonality makes the magnetic energy additive in these bands.
Keep the radial trial and all source quadratures fixed. Independently
add degrees 145--176 **only in the flux measurement**. Show the
signed-error changes on all forty paths, as well as the maximum on
each group. On the five older closed loops the imposed voltage change
is zero: report volts, not a relative error divided by zero. Only
four of those five loops are withheld; the fifth is a source control.

For continuation to a trajectory, distinguish a pointwise spline
derivative at a boundary from the flux conjugate to its boundary
value in the same radial work form. For the current-generated field,
write :math:`-s''+\ell(\ell+1)s/r^2=f=-rj_{\rm DF}` with
:math:`s(r_I)=s(R_M)=0`. Let :math:`h_I,h_M` solve the homogeneous
equation and equal one on the named boundary and zero on the other.
Integration by parts gives the two *radially oriented* slopes

.. math::

   s'(r_I)=\int h_I f\,dr,\qquad
   s'(R_M)=-\int h_M f\,dr.

The discrete analogue uses homogeneous lifts in exactly the radial
Galerkin space of the energy. It is the boundary reaction of that
space, not a fitted derivative. There is an independent check:
integrate the particular-field normal kernels and cancel those two
normal fields with solid harmonics. The resulting lower and upper
scalar traces must be the same two slopes. The quadratic potential
energy of the independent normal fields then adds to the zero-normal
current-field energy by integration by parts; this does not discard
cross terms between any currents, sheets or their returned fields.
On the actual switch rates this comparison now agrees to 0.00120%
at the lower sphere and 0.00000116% at the upper sphere on degrees
1--24 and 28 radial panels. The point derivatives of the splines do
not give comparable agreement. Retain the variational flux and
repeat the comparison over the harmonic range actually used in the
steady boundary work.

The current switch does not by itself repair a steady-state equation:
in :math:`H\dot x+Ax=f`, the mass :math:`H` drops out at steady
state. The fields defining the boundary work :math:`A`, however, must
come from the same currents as :math:`H`. Do not combine the new
mass with endpoint traces prepared for an older current space or
source rule. The saved interior radial loads can be reused. If
:math:`K_{ii}s=f_i` is the interior Dirichlet solve and :math:`e`
indexes the two omitted endpoint splines, then integration by parts
gives

.. math::

   \begin{pmatrix}s'_{\rm work}(r_I)\\-s'_{\rm work}(R_M)\end{pmatrix}
   = f_e-K_{ei}s .

Here the subscript denotes the variational flux, not the pointwise
derivative of an approximate spline. Only two additional source-load
rows per harmonic are needed for the discrete slopes, not another
radial field fit. The two clamped
endpoint splines have support on the first and last knot intervals;
for the interpolated global sources, integrate the *same* source
interpolant against them. This reduction concerns the poloidal traces
only. The toroidal traces, ionospheric sheet current, Hall signs,
upper load and independent boundary-normal fields must still enter
the full work. Check the resulting slopes by independent continuation
before using the steady state as initial data.

.. list-table:: Evidence needed on the same final trajectory
   :header-rows: 1

   * - Gate
     - Independent check
     - What does not suffice
   * - Steady initialization and dynamics
     - Recomputed full work; response-space refinement and full ODE defect
     - A GMRES estimate or a projected temporal residual
   * - Boundary and field-line induction
     - Boundary-law electric circulation plus reconstructed magnetic flux rate
     - Defining the magnetic rate from that same electric circulation
   * - Currents and interfaces
     - Direct volume/sheet flux, curl and resolved separator-crossing patches
     - Dropping singular terms or checking only one smooth side
   * - Magnetic energy
     - Full-state mass, independent field energy and controlled mixed-term tails
     - Finite-band energy alone or agreement on a different history
   * - Convergence
     - Fixed physical observables with separate and coordinated refinements
     - Refining quadrature while holding a limiting trial space fixed

Report total fields, the pre-step reference and the response separately.
State both absolute residuals and their physical normalization; retain
zero-response cases without an artificial relative-error floor. Fixed
finite-area tests near the separator are the target, not uniform
pointwise accuracy at a permitted idealized singularity. The existing
component controls guide the error budget; they do not automatically
bound newly excited dynamic directions.

What the cap ribbon currently establishes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

At 0.5 s the 24-direction solution has a -0.3426 V Faraday defect
on the fixed cap leg 1 arc at apex longitude 0.7 rad, spanning apex
radii 1.5125--1.575 reference radii. Two different calculations using
the *same finite-band magnetic field* see it: integrating the mapped
minus prescribed upper electric field gives -0.3413 V, while integrating
the magnetic vector potential around the perimeter gives -0.3426 V
after adding the two boundary voltages. They need not individually
vanish for this comparison to hold. It tests geometry, orientation and
the two reconstructions, not the accuracy of the trajectory by itself.

Keep that trajectory and those voltages fixed. Evaluating just the
toroidal magnetic flux from the actual FAC and sheet sources on each
sphere, instead of truncating their field at harmonic degree 192,
gives -0.00198 V on the same arc. The independent comparison of
endpoint magnetic flux changes with time-integrated voltage gives
+0.00598 Wb instead of -1.00666 Wb on the 0.5--5 s interval.
This identifies the dominant source of *this* discrepancy. It does not
bound the remaining poloidal field, other ribbons, or the energy error.
Refining the current observation and comparing on a separately solved
32-direction trajectory tests this explanation without changing either
boundary law.

Including both boundaries' own potential fluxes on their respective
arcs gives -0.00203 V and +0.00581 Wb on that same cap. With the
identical observation on the 8-, 16- and 24-direction trajectories,
the largest absolute 0.5 s defect over all 12 ribbons falls from
9.588 to 0.242 to 0.0316 V. The largest initial defect is still
0.249 V at 24 directions, on a different, longitude-oriented cap
ribbon. Individual ribbons need not improve monotonically.

There is a separate test of the *shape in time* of the remaining
error. Fix one amplitude per ribbon from its initial Faraday defect;
predict later voltages from the projection of the full ODE residual
onto its initial direction, without using later electric or magnetic
observations. At 24 directions the largest disagreement on the 12
ribbons at 0.5, 5 and 20 s is 0.334, 0.109 and 0.078 mV. Integrating
the same predictor reproduces the independently measured endpoint
flux defects on the three time intervals to within 0.00163 Wb.
Agreement supports a temporal truncation contribution. It does not
predict the spatial amplitudes, exclude errors with the same time
dependence, or reduce the physical defects used for acceptance.

Before the direct poloidal sheet replacement, the prospectively
specified 32-direction check gave worst
absolute ribbon defects of 62.79, 8.19, 2.60 and 0.130 mV at the four
times, and 0.00960, 0.00464 and 0.00354 Wb over the three intervals.
The predicted later voltages disagree by at most 0.904, 0.250 and
0.191 mV. Over 0.5--5 s the prediction misses by up to 0.00403 Wb,
comparable to the actual 0.00464 Wb maximum; at 20 s its largest
voltage error is also larger than the largest measured defect. A
single time profile is not an explanation of the remaining errors.

Pointwise electric induction and magnetic controls
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

An integral can be small because of cancellation. Test the mapped
Cartesian field on each of the 12 cap probes and both fields arriving
at the six closed apex probes. The native toroidal vector potential
has one-form :math:`A_T\cdot dx=\psi\,dr`. In a fixed field-line
chart :math:`x(q^1,q^2,s)`, its exterior derivative gives

.. math::

   \dot b_T\cdot(x_s\times x_i)
      = -r_s\left.\partial_i\dot\psi\right|_r,\qquad
   e_{i,T}^{\rm ind}=\int_{r_I}^{r_{\rm end}}
      \left.\partial_i\dot\psi\right|_r\,dr .

The two terms containing the derivative of the endpoint radius cancel:
this holds for a moving apex as well as a fixed-radius cap. The
longitude and meridional derivatives are taken analytically on the
joined shell splines and Fourier series. A radius-only gauge term
vanishes. The integration labels an actual traced leg by radius; it
does not assume the main field is radial. Independent dipole tests
include non-axisymmetric currents, sheets, partial legs and both
hemispheres. Subtract the original harmonic toroidal field integrated
on the original ribbon before adding this sector; do not change either
electric law.

On the 24-direction history the native radial rule (order 16 per
interval) changes the maximum 0.5 s mismatch from 4.732 to 0.0511
microvolts/m on the caps and from 2.007 to 0.0531 microvolts/m at the
closed apices. Also replacing the two boundaries' own vector-potential
terms gives 0.0573 and 0.0539 microvolts/m. Doubling radial order
from 8 to 16 changes every 0.5 s endpoint mismatch vector by less
than 0.00010 microvolts/m. This checks radial, not angular,
resolution. The calculation retains
all signed components and the interior finite-offset traces. This is
a pointwise sector diagnosis, not pointwise convergence at a singular
interface or a bound on the poloidal continuation.

The analytic initial normal-rate test now includes the saved
32-direction trajectory. At fixed magnetic degree 192, lower/upper
whole-sphere RMS defects are 0.922/0.0900, 0.541/0.0251 and
0.304/0.0123 pT/s for 16, 24 and 32 temporal directions. At 24
directions, refining the observer to 256/192 exposes additional
high-degree power: the lower all-degree defect increases to 0.589
pT/s while its degree-1--80 error stays 0.326 pT/s. Distinguish a
fixed physical band from a growing norm. The upper exact signal is
5.024 pT/s; the lower exact signal is zero.

Why a local surface loop got worse at 32 directions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Let :math:`P_L` denote truncation to the magnetic observer's harmonic
band, :math:`c` the distributional surface curl of the physical
boundary E, and :math:`S` a fixed oriented patch. Its actual defect is

.. math::

   D(S)=\int_S(\dot b_{r,L}+P_Lc)\,dS
      +\left(\oint_{\partial S}E\cdot dl-\int_S P_Lc\,dS\right).

The first term tests both quantities in the same band. The second
is circulation that the projected curl does not reproduce. It is
not permission to define a missing magnetic flux from E. The
magnetic-area replay agrees with the archived fluxes within
1.5e-13 V on all 28 patches; doubling the weak-curl quadrature
changes the projected circulation by less than 1.7e-12 V.

On the lower, separator-crossing leg-0 patch at longitude 0.7 rad
and 0.5 s, the signed decompositions at degrees 1--192 are
-0.03525 + 0.11252 = 0.07727 V at 24 directions and
+0.01520 + 0.14304 = 0.15824 V at 32. At the initial instant the
second term is below 1.2e-9 V on every patch, so it cannot explain
the initial defect. At all four times the maximum of the first term
improves on each sphere, both through 192 and through fixed degree
80. The finer observer on the same history and independent
own-boundary flux, not removal of the second term, test how much
of the remaining loop defect is due to angular representation.

Direct sheet flux on a spherical patch
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a **closed contour on one sphere**, the normal flux of the free
sheet field is the circulation of its Coulomb vector potential. This
uses the actual Cartesian current element along each traced leg, not a
radial continuation. The upper-boundary law must still see the total
magnetic scalar trace. In degree :math:`\ell` its regular image has
:math:`\ell/(\ell+1)` times the free upper normal field and continues
inward as :math:`(r/R)^{\ell-1}`. If :math:`F(\rho)` is the free flux
through the same **angular** aperture at radius :math:`\rho\ge R`,
the image flux at :math:`r` is therefore

.. math::

   \Phi_{\rm image}(r)=\frac rR\left[
   F(R^2/r)-\int_0^1 F(R^2/(ru))\,du\right].

Each exterior flux harmonic scales as :math:`\rho^{-\ell}`, so the
integral supplies exactly :math:`1/(\ell+1)`. The point-source integral
is logarithmic and evaluated analytically; no exterior state is added.
Analytic tilted current layers of degrees 1, 2, 3 and 5 check the free
flux and its image separately, on both sides of the source. The IGRF
comparison replaces only the matching finite-band sheet term. A smaller
spread between cutoffs after adding the same direct field is expected
by linearity; it is not independent proof of Faraday convergence.
The first test uses the two patches most sensitive to magnetic degree
at 0.5 s. Their perimeters miss the sheet; the crossing test below
uses a separate quadrature.

At 0.5 s on trajectory 24, the signed lower-patch defects at magnetic
degrees 192 and 256 were +14.47 and +1.28 mV. Replacing the sheet
contribution by its direct value gives +9.14 and +8.38 mV. The upper
pair changes from +2.59/+4.52 to +2.48/+2.49 mV. The last joint change
of contour and source-longitude quadrature changes the direct results
by at most 0.0011 mV; the separate last along-sheet refinement changes
them by at most 0.00072 mV. The independent harmonic calculation
reproduces the previously measured sheet increments in degrees 193--224
and 225--256 to within ``3e-14 V`` on these patches.

The old small lower value was not a converged physical result. Nor does
the direct observer eliminate the defect: at 32 temporal directions,
with degree 192 for the other magnetic terms, these same two patches
give -24.56 and -6.70 mV. On 0.5--5 s the lower-patch integrated
defect is -0.0593 Wb at 24 directions and -0.0257 Wb at 32. These
paths are off the sheet; Faraday is still required there. The next
discriminator is the paired re-solve with the refined magnetic-energy
form, evaluated with the *same* observer and an independent energy
check. Refining only the sheet quadrature cannot answer that question.

On the lower sphere the sheet meets a crossing contour at the traced
footpoint. Integrate that corner in three coordinates: distance along
the contour, source longitude from the crossing and source distance
from the footpoint. Splitting the box into three pyramids gives a
quadrature Jacobian proportional to the square of the largest scaled
coordinate. The physical Coulomb kernel is unchanged. A dipole test
independently integrates the nonzero radial Biot–Savart field over a
patch crossing the footprint; the separate free fluxes of its northern
and southern sheets agree with the contour result within 2 ppm.

With that observer, all 24 fixed lower patches (16 crossing, eight
disjoint) can be compared on the original evolution mass. At 0.5 s
the RMS Faraday defect is 161.0, 21.7 and 16.8 mV for 16, 24 and 32
temporal directions. The corresponding maxima are 278.9, 43.0 and
47.9 mV. Over 0.5--5 s the maximum endpoint-flux versus integrated
voltage defect falls from 0.212 to 0.073 Wb at 24 to 32 directions;
over 5--20 s it *rises* from 0.041 to 0.046 Wb. These are physical
defects, not predictions from the reduced ODE residual.

On the narrow crossing patch at longitude 0.7 rad, leg 0, its
0.5 s signed defect changes from -30.5 to +47.9 mV. Of that +78.4 mV
change, +100.3 mV is the electric circulation, -22.1 mV is the
lower-potential flux rate, and only +0.39 mV is the direct sheet flux
rate. The final sheet-quadrature refinement changes any 0.5 s defect
by at most 0.032 mV. This identifies which *solved fields change*,
not which field equals its continuum value. It rules out blaming
this reversal on the crossing quadrature. The evidence is in
``coupled-lower-native-sheet-faraday-through-n032-20261118.json``.
Evaluating the lower Ohm law on the difference of the two states
locates the +100.3 mV electric change: the Pedersen contributions
from the source and free-scalar parts of the divergence-free sheet
current are -175.0 and +275.3 mV. These are two contributions to
*one* horizontal ionospheric current, distinct from the separating
sheet in the gap. The Hall contributions almost cancel. This sum
reproduces the independently saved electric differences to within
``2e-11 V`` across all 24 patches and four times. For the signed
components see ``coupled-lower-electric-sector-change-n024-n032-20261118.json``.
Compare the net current, not just its two coordinate contributions,
when evaluating the paired evolution masses on these same patches and
time intervals. No increase in sheet quadrature is indicated here.

.. _igrf-local-work-test:

Which part of local Faraday does the evolution enforce?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Vary only the free scalar on one sphere by a smooth test function
:math:`h`. The test sheet current is :math:`n\times\nabla_S h` on both
spheres. On the lower sphere the gap-minus-ball magnetic potential
jump is :math:`+h`; on the upper sphere the total magnetic potential
variation is :math:`-h`. Integrating the magnetic energy pairing
by parts against a solenoidal field rate therefore gives
:math:`-\int h\,\dot b_r\,dS` on either sphere, using *outward radial*
components on both. The electric boundary work similarly gives
:math:`-\int h\,\operatorname{curl}_S E\,dS`. Thus the physical voltage
should equal the **negative full scalar equation residual** tested with
:math:`h`. The reduced temporal Galerkin equations do not make every
such full equation vanish. A manufactured current-carrying shell plus
regular lower ball checks the magnetic sign independently on both sides.

The physical check uses independent Schmidt moments of the observed
normal field rate and distributional curl of the boundary-law E.
The solver check uses its stored actions on the temporal directions,
not the physical observations. Test localized, positive band-limited
windows and harmonic projections of the *actual oriented patches*.
Check the native interpolation away from its nodes. At 32 directions
and magnetic degree 192, the broad windows (degrees 14 and 46) agree
term by term across both longitudes and spheres to within 3.4 nV
magnetic and 0.036 nV electric, while the physical defects are mV.
Using the independent degree-256/radial-order-192 magnetic
reconstruction on this same history raises the worst broad-window
magnetic difference to 6.74 microvolts. At 0.5 s the largest lower
and upper differences are 1.00 and 3.32 microvolts against physical
defects of 20.9 and 25.7 mV. Thus agreement to nanovolts at the
matched cutoff is not a magnetic error bound; the higher cutoff
nevertheless leaves the resolved temporal discrepancy intact.
The narrower sharp-patch projections need not be well represented
pointwise by the native Fourier space. Agreement of two measured work
integrals there does not prove equality of the test functions.
Doubling the longitude sampling used to fit those *same* tests
(384 to 768) changes no individual measured work term by more
than 1.1 pV. Yet the largest held-out errors of the degree-192
aperture tests remain 0.097 below and 0.308 above, in units of a
unit aperture. This rules out longitude **sampling of the test**
as the explanation here, not missing spatial modes in the solution.

For the narrow lower crossing patch at leg 0, longitude 0.7 rad,
the 24-to-32 change at 0.5 s can now be separated in another way.
Of the +78.36 mV change in the **unfiltered** physical error, +50.45 mV
is already in the full scalar work tested through degree 192. The
remaining +27.91 mV is the change of the sharp edge relative to that
band: +30.52 mV electric and -2.61 mV magnetic. The measured
work-versus-observer difference changes by less than 0.0001 mV.
These are signed components of a change, not error bounds or
corrections to be subtracted. The smooth-window result isolates a
temporal truncation error on resolved scales; it does not explain
away the higher-band sharp-edge remainder.

The paired re-solve changes the evolution's magnetic energy
representation while keeping the physical tests fixed. Compare
the smooth scalar work first. If the independent sides still agree
term by term while the broad-window defect persists, change the
time approximation before refining sheet quadrature. Separately,
compare the actual endpoint flux changes of all 28 unfiltered patches
with their own history's integrated boundary voltage. A small projected
residual or global energy error cannot stand in for that check.
If a fixed, resolved physical observable remains wrong after both the
full temporal work defect and the independent spatial integration
errors are demonstrably too small to explain it, reopen the boundary
or interface equations. Do not treat greater resolution as the answer
by default.

The first paired checkpoint (four directions) illustrates why the
choice of diagnostic matters. At 0.5 s the two evolutions differ by
119% in the scaled norm of the **lower free-scalar rate**, relative
to the refined trial. That is not a 119% electric-field error. The
largest changes of the independently observed electric circulations
are 1.10 mV below and 0.149 mV above. In the common dissipative load
seminorm, :math:`(v^T W v)^{1/2}`, the difference is 0.00270% of
the refined **rate**; for the displacement from the initial state it
is 0.00277%. Direct integration of the difference fields over both
spheres at two independent quadratures reproduces the discrete load
work to within two parts in ten million at this checkpoint
(``coupled-paired-mass-direct-boundary-load-n004-20261118.json``).
This compares two solutions; it
does not compare either to exact Faraday or determine its magnetic
energy. Later paired checkpoints and the independent field tests
remain necessary.

The complete magnetic energy check on the original 32-direction
trajectory includes the two native potential self terms, native
toroidal energy and all retained mixed terms. Its residual changes
from 0.0081--0.0096 W at magnetic degree 192 to
127.4/116.5/49.2/2.10 W at degree 256 at 0/0.5/5/20 s. The
independent boundary powers have magnitudes 95.53/83.95/23.07/0.932 MW.
An independent Chebyshev-polynomial integral reproduces the baseline
toroidal Gram matrix within ``1.9e-15`` relative. This measures
the sensitivity to the magnetic band and radial rule on the same
history; it does not bound the remaining energy tail or validate
the paired evolution. See
``coupled-same-trajectory-boundary-work-and-energy-20261118.json`` and
``coupled-energy-polynomial-gram-n032-20261118.json``.

Observing the poloidal sheet without a harmonic cutoff
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

On a fixed trajectory, replace only the sheet contribution to the
magnetic observation: total observed flux minus the sheet in that
observer's own harmonic space, plus the directly integrated sheet.
Both sheet calculations include the regular magnetic field that keeps
the upper tangential poloidal trace fixed; neither clamps the normal
field or uses a measured electric voltage. The source and observation
paths follow the traced IGRF lines. The source integral is split at
equal **radii** because the inner and outer radial Green kernels differ,
not because currents flow radially. Geometry weights are independent
of time and can be applied to the saved rates or to actual differences
of endpoint states.

For finite-width ribbons the direct calculation integrates the field
through the ribbon; the harmonic comparator integrates its vector
potential around the oriented perimeter. Closed ribbons use the two
legs with opposite orientations. Independent conical-flux and tilted
dipole tests check these signs. A stable difference between the two
harmonic cutoffs after replacing their sheets is not sufficient:
also refine the direct integration and check the absolute mismatch
against the electric-field circulation on the same physical loop.
The two signed reports are
``coupled-sheet-poloidal-ribbons-n024-20261118.json`` and
``coupled-sheet-poloidal-ribbons-n032-20261118.json``.
On the latter history the two finest direct sheet quadratures change
the 0.5 s ribbon flux rate by at most 0.00324 mV and the three interval
fluxes by less than 0.000010 Wb. These are integration controls, not
bounds on the remaining distributed field or on the solution.

The poloidal flux that remains after this sheet replacement can be
separated without using either electric boundary law. Integrate the
vector potential of each solid-harmonic continuation around the ribbon.
Then integrate the distributed FAC separately: remove the known sheet
from the **current** moments before the radial Green integral, and
retain the distributed field's upper image. On the original 32-direction
history at 0.5 s the largest change between the two magnetic
reconstructions is +0.707 mV (closed apex-direction ribbon at 0.7 rad).
The lower magnetic potential contributes +0.282 mV, the distributed FAC
+0.425 mV and the upper potential less than 0.000001 mV. Direct
integration from the currents agrees with the independent field
decomposition on all twelve ribbons to within 1e-9 mV at both cutoffs.
The total defect on the cited ribbon is still +12.07 mV. This measures
what changed between cutoffs, **not** what lies above the finer cutoff.
The signed components are in
``coupled-ribbon-poloidal-source-budget-20261118.json``.

.. _igrf-physical-interface-tests:

What can a discontinuity explain?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use three tests on the same trajectory, with the same IGRF field lines.
They do not all have the same convergence target.

* **At the lower footprint**, let :math:`\nu` point from the closed
  side toward increasing apex radius and :math:`\tau` along increasing
  apex longitude. The sheet FAC supplies :math:`[K]\cdot\nu`; Faraday
  requires :math:`[E]\cdot\tau=0` on a fixed separator with no
  line-supported normal magnetic flux. Evaluate the two current
  splines and the lower load on the *same* curve. For an outward-oriented
  lower patch, its interface contribution to the electric circulation is
  :math:`\int (n\cdot(\nu\times\tau)) [E]\cdot\tau\,dl`. It vanishes
  for patches not crossing the footprint. At 0.5 s on the original
  32-direction trajectory, the maximum sampled pointwise jump is
  0.000394 microvolts per metre on the two rings. The integral of its
  absolute value over the 825 km crossing arc of the worst lower patch
  is 0.2973 mV versus a +47.86 mV total Faraday defect at magnetic degree
  192. This compares terms of the actual patch, not a zero-width probe to
  an area average. It does not bound the effect of changing the solution.
  An independent IGRF trace checks the endpoint geometry; arc integrations
  use 8, 16, 32 and 64 Gauss points.
* **Inside the gap**, Ampère's law on a positively oriented spherical
  loop equates the magnetic circulation divided by :math:`\mu_0` to
  the FAC enclosed by the same tube at the ionosphere, including the
  separating sheet. Its tangential poloidal field is a surface gradient
  and integrates to zero. Over 60 complete loops at three radii and
  four times, refining the native toroidal field on the *same* original
  32-direction history reduces the worst discrepancy from 8.28 to 1.88
  to 0.146 mA, and the current-rate discrepancy from 6.36 to 1.51
  to 0.1095 mA/s. These are finite-area equalities; no interface
  extrapolation or electric load enters.
* **Across the magnetic sheet**, the prescribed sheet current fixes the
  tangential magnetic jump and the normal jump vanishes, but only in
  the one-sided *limit*. The two fields sampled a finite distance apart
  also contain the ordinary variation of the field. For the 0.5 s
  magnetic rate at 15 km on each side, replacing the finite-band sheet
  by its directly computed field reduces the RMS deviation from the
  required jump from 65.3% to 4.16%. At 30 km it is 8.09% after the
  replacement. The normal component at 15 km is 0.080% on the same
  current-jump scale. This supports the magnetic reconstruction, not
  the accuracy of the evolved sheet amplitude.

  The finite-distance effect reproduces on the finer 16-direction
  trajectory. At 0.5 s the total magnetic-rate difference at 15 km
  disagrees with the limiting jump by 3.79%. Extrapolating the
  independently integrated fields at 15, 30 and 60 km to zero distance
  gives a 0.212% discrepancy. As a separate check, the 30, 60 and
  120 km observations predict the measured 15 km difference to 0.124%
  of the required jump. These are vector RMS values on twelve interior
  probes, not a pointwise convergence claim at a footprint or a way
  of correcting the field used in the simulation.

Likewise, finite-separated longitude electric covectors are **not**
required to agree. On the original history at 0.5 s, at radius 1.2,
leg 0, longitude 0.7, the two closest saved probes are 132 km apart.
The transported lower field contributes +8.95 V/rad to their difference,
the native toroidal induction +0.27, and the remaining degree-192
poloidal induction -4.06; the sum is +5.17 V/rad. At radius 1.35 the
transported lower term is unchanged, as it must be. The discriminating
Faraday observable is flux rate plus electric circulation on a *closed*
path, not the difference between these two samples. Signed quantities,
quadratures, trajectory identities, and the early matched eight-direction
comparison are in
``coupled-interior-and-footprint-transmission-summary-20261118.json``.

.. _igrf-fixed-rate-boundary-test:

What survives solving the boundary equations at fixed magnetic rate?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

At a saved time form the full work residual
:math:`r=H\dot x+Wx+f`. On each boundary separately, keep both the
magnetic flux rate and the source currents fixed and solve
:math:`W_{\chi\chi}\delta\chi=-r_\chi` for the free scalar.
Evaluate the additional electric circulation from the resulting current
and the physical load on the original paths. As a separate control one
can solve *all* the work rows at fixed magnetic rate. Neither operation
evolves a new state. The independently measured flux rate does not change.

On the narrow lower patch crossing the separator (leg 0, apex longitude
0.7 rad), the scalar-only results for 24 and 32 time directions differ by
less than 0.002 mV at 0.5 s at each of the two magnetic cutoffs, although
the original results differ by about 78 mV. Solving all work rows on the
24-direction history changes the scalar-only result by just 0.0061 mV on
this patch. It matters on other paths: the largest degree-256 ribbon
defect at this time is 12.65 mV after the scalar-only solve and 7.76 mV
after the full work solve. A boundary result is not a ribbon result.

For any native test with magnetic voltage :math:`B_h`, the sharp-patch
balance splits exactly as
:math:`(\dot\Phi_P-B_h)+(\oint_{\partial P}E^\star\cdot dl+B_h)`.
For the 32-direction history, the degree-256 observer and the fitted
degree-192 patch test, these terms are −111.00 and +130.55 mV. For the
fitted degree-64 test they are −403.06 and +422.61 mV. The same +19.55 mV
survives. These pieces depend on the chosen test: their magnitudes do
not identify either physical field as wrong. The next discriminant is
spatial: change the magnetic representation in the actual evolution and
compare the same signed physical quantities, including at resolved scales.
The signed results for both cutoffs, checks of the original work rows,
and the independent initial full-work inverse comparison are in
``coupled-fixed-rate-faraday-separation-20261118.json``.

.. _igrf-poloidal-sheet-cutoff:

Which magnetic contribution is missing at the sharp aperture?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The native potential self energies and native toroidal sector do not
complete the **poloidal** field of the separating sheet. In the original
evolution its current–potential energy pairing stops at degree 192.
The independent observer replaces the finite-band sheet flux by direct
integration of the two directed legs, including their upper magnetic
image. These are not the same representation of the magnetic rate.

There are three independent checks, using the scalar-balanced fixed-rate
controls described above:

* On the 32-direction crossing patch at 0.5 s, integrating the actual
  magnetic rate and electric curl through degrees 192, 200, 224 and 256
  gives +0.00017, +1.8215, +6.3055 and +11.1865 mV, respectively.
  The unfiltered result is +19.5477 mV. Two independently sampled
  surface quadratures give the same conclusion. Solving for a change
  :math:`\delta K=n\times\nabla_S\delta\chi` with the actual Hall/Pedersen
  load, using only geographic harmonics through degree 80, leaves the
  *unfitted* patch result unchanged to 0.00001 mV. This is a test of
  the lower scalar equation, not a proposal to smooth the solution.
* Split the measured magnetic flux into the original finite mixed-field
  band, the independently integrated sheet excess, and the change in
  the other retained terms at the finer observer. On this patch the last
  two terms give +20.1634 and −0.6160 mV. With the electric field
  balanced against the original mass, this magnetic-only prediction
  misses by at most 0.0012 mV below and 0.0030 mV above across the
  measured patches at 0.5 s. On the 12 ribbons, even after balancing
  *all* work rows on the 24-direction control, the largest unexplained
  voltage is 0.4085 mV; the largest total is 7.7623 mV. A surface
  identity does not establish the full gap mapping.
* Integrating only the two sheet currents gives their two boundary
  normal fields and a reciprocal map back to the sheet amplitudes.
  No electric observation enters this map. Across the whole lower
  sphere in degrees 193–256 on the 32-direction control, subtracting
  the predicted sheet rate leaves **10.08%** of the defect RMS;
  subtracting the observed total poloidal current field leaves **0.73%**.
  A conditional lower scalar solve driven by the sheet rates alone in
  that band changes the sharp voltage by −11.8249 mV, leaving +7.7227 mV.
  Using the full defect in that band and below leaves +8.3372 mV.
  The sheet-only value is smaller on this one patch because of
  cancellation, not because discarding the volume current is preferable.

The same accounting also explains the *unmodified* trajectories.
On the target patch their measured −31.1211 and +47.2407 mV equal,
to within 0.0004 mV, the sum of three independently computed terms:

===============  =================  ======================  =====================
Time directions  Scalar work error  Sheet above degree 192  Other magnetic change
===============  =================  ======================  =====================
24               −50.6679 mV        +20.1617 mV             −0.6151 mV
32               +27.6930 mV        +20.1634 mV             −0.6160 mV
===============  =================  ======================  =====================

The first column of voltages is the negative of the load increment
computed from the original work residual; the last two use only
magnetic sources. The actual loop voltage is used to **test** this sum,
not as input to any of its three terms.

Signed path and interval budgets, spectral controls, and the blind
source-to-field calculation are in
``coupled-sheet-cutoff-diagnosis-20261118.json`` and
``coupled-sheet-normal-transfer-n024-n032-20261118.json``.
The magnetic-only prediction for the actual early eight-direction
paired trajectory is +8.6119 mV from the sheet **above 256**, versus
+20.8915 mV above 192 on the corresponding original trajectory. It is
not a prediction that the *total* eight-direction defect equals those
values. See ``coupled-sheet-tail-prediction-20261118.json``.

For a physical repair, the same magnetic contribution must enter the
boundary-normal work, its reciprocal current work and the magnetic
energy. This reciprocity can be tested on the **actual** saved states
and rates. For a magnetic potential with lower jump :math:`\chi` and
upper trace :math:`U`, integration by parts in the gap and lower ball gives

.. math::

   \int b_P\cdot b_J\,dV
   = -a^2\int \chi\,b_{Jr}(a)\,d\Omega
     + R^2\int U\,b_{Jr}(R)\,d\Omega .

Use the free current and the compensating upper potential when comparing
with the archived volume integral, or move the compensating potential
into the current field on **both** sides. The magnetic fields are
unchanged; the named energy sectors are not. With the same decomposition
on both sides, the cross-power difference from direct volume integration
is below :math:`3.1\times10^{-8}` W at all four times on both original
histories. In degrees 193–256 at 0.5 s on the 32-direction trajectory
the sheet–potential cross power is −3.163 W and the distributed-current–
potential cross power is +0.093 W, for −3.070 W together. The calculation
includes the derivative of **both** factors. These are mixed powers,
not a total energy defect or a missing dissipation. See
``coupled-sheet-potential-mixed-power-n024-n032-20261118.json``.

The full added-band calculation is
``coupled-complete-sheet-volume-poloidal-band-n032-20261118.json``.
For each actual saved state and rate, separate the sheet and distributed
poloidal current in the gap **before** computing their energy. Include
the regular lower ball, upper image and its cross terms; do not add the
already-native potential self energies or the toroidal sector again.
At 0.5 s the contributions to the energy **rate**, in watts, are:

.. list-table::
   :header-rows: 1

   * - Sheet self
     - Distributed self
     - Sheet × distributed
     - Sheet × potential
     - Distributed × potential
     - Total added band
   * - +111.3992
     - +0.0007
     - +7.9836
     - −3.1625
     - +0.0930
     - **+116.3139**

The opposite-boundary potential correction is retained; it is below the
display precision in degrees 193–256. The independently observed complete
rate change is +116.4502 W. Their 0.1363 W difference includes changes
within the common band under the two observers' quadratures. The
added-band integration itself changes by less than :math:`7\times10^{-10}`
W across its two radial rules at the four times. This is quadrature
agreement for the represented sources, **not** a bound on degrees beyond
256. A change only to boundary voltage would miss the largest energy
term. The paired evolved histories and their independent ribbon and
energy tests remain acceptance gates.

Independent magnetic rates on resolved scales
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The two boundary normal fields need no interpolation of the magnetic
field in the gap. Write the tangential current component multiplying
:math:`n\times\nabla_\Omega Y_{\ell m}` as :math:`j_{DF}(r)`.
The radial Green moments of the *free* current field at :math:`a,R` are

.. math::

   \begin{pmatrix} b^J_r(a) \\ b^J_r(R) \end{pmatrix}
   =-\frac{\ell(\ell+1)}{2\ell+1}\int_a^R j_{DF}(r)
      \begin{pmatrix} (a/r)^{\ell-1} \\ (r/R)^{\ell+2} \end{pmatrix} dr .

These are outward radial coefficients on both spheres, in the benchmark
units. The current includes both traced volume currents and the two sheet
legs. The free exterior multipole has
:math:`b^J_{CF}(R)=-b^J_r(R)/(\ell+1)`; the potential to continue has
upper trace :math:`U-Rb^J_{CF}(R)`, not :math:`U`. Apply the same maps
to rates, or directly to endpoint differences. Independently project
the curl of the physical boundary load by integration by parts. No
electric data or temporal work row enters either Green integral.

``scripts/tools/observe_resolved_faraday.py`` implements this comparison.
Its manufactured test prescribes :math:`b_r(r)`, obtains the tangential
field from zero divergence and the current from Ampère, and checks both
normal traces. On the eight- and 32-direction original trajectories,
every geographic magnetic coefficient through degree 80 was compared
with the corresponding full-volume field. On the 32-direction history,
the independent 48-shell and archived high-resolution results differ by
0.000374/0.0000141 pT/s RMS below/above at 0.5 s. The electric-curl
replay differs by less than :math:`2\times10^{-11}` pT/s RMS.

On the evolved 12-direction trajectories the total resolved defect is
almost unchanged by increasing the poloidal mass from degree 192 to
256. This conclusion is not based only on the 0.5 s sample: using 64
radial nodes the finer trajectory's lower/upper relative defects are
36.86/3.31% at 0.5 s, 6.32/5.03% at 5 s and 2.81/1.49% at 20 s.
The corresponding original **32**-direction values are 1.02/0.0386%,
0.131/0.0481% and 0.0153/0.00387%; this is a time control, not a
32-direction result for the finer mass. At the step use an absolute
lower residual, since the lower electric curl initially vanishes.

An independent time test uses endpoint magnetic differences, not
instantaneous rates at either end. Evaluate the affine boundary load
on the exact interval mean of each trajectory's projected exponential.
The finer 12-direction lower flux-change defects over 0--0.5, 0.5--5
and 5--20 s are 0.405, 0.531 and 0.279 pT RMS; at the original 32 they
are 0.0178, 0.00775 and 0.00643 pT. These are spatial RMS differences
in magnetic field, **not** integrated patch fluxes in webers. The
complete magnetic endpoint changes and independent unfiltered voltage
integrals were replayed on the original 32-direction control.

One can test the time-error explanation without fitting the later
observations. Subtract the independently measured steady curl for the
final affine drive. Use the observed zero-time error pattern and the
signed rate of the last computed time coordinate to predict all
subsequent geographic harmonics. On the finer 12-direction history the
unexplained degree-80 component is at most 0.012% of the actual defect
at the three held-out times on either sphere. On the original 32-direction
history, already close to balance, it accounts for 53%/60% below/above
at 20 s (0.0000863/0.0000106 pT/s RMS). Thus a common time profile is
diagnostic of the large early error, not a physical correction and not
a reason to discard smaller spatial or observational errors.

The 16-direction checkpoint supplies a new test of that prediction,
using the same rule without fitting a time or a harmonic coefficient.
On the finer trajectory, the unexplained fraction of the **defect**
is 0.0020% / 0.0044% below / above at 0.5 s, and remains below
0.017% on each sphere at 5 and 20 s. This diagnoses the degree-80
boundary error; it is not a prediction of the unfiltered sheet flux.
See ``coupled-held-out-temporal-profile-n016-20261118.json``.

The signed spectra, physical apertures, independent controls and
intervals are recorded in
``coupled-resolved-early-boundary-validation-20261118.json``,
``coupled-resolved-held-out-temporal-profile-20261118.json`` and
``coupled-resolved-interval-Faraday-n012-and-reference-20261118.json``.

An unfiltered physical test isolates the time and magnetic cutoffs
without modifying the solution. In each of the 12-direction histories
find the first sign change of the last time-coordinate rate in 0.5–5
and 5–20 s; evaluate both histories on the union of their zero times,
as well as the four fixed validation times. On the finer history at
its own zeros (1.545360 and 8.683883 s), sum the electric circulation,
native lower potential flux, mutual potential, and the *finite* degree-256
distributed and sheet current fields. The signed sums are +0.000560
and +0.000331 mV. This calculation uses neither a fitted voltage nor
the unfiltered sheet. Replacing just that sheet by its direct field
adds +6.7271 and +1.4245 mV. The direct sheet quadrature control changes
the physical voltages by 0.0254 and 0.0052 mV; the sub-microvolt
in-band residual is **not** an uncertainty bound for the physical flux.
On the original evolution the directly summed degree-192 residuals are
+0.0105 and −0.00049 mV at its zeros. Refining the distributed field
to 256 adds −0.345 and +0.090 mV, so do not attribute all of the
original observer change to the sheet. At the fixed 0.5 s sample the
full finer-observer defects are instead −384.85 / −389.95 mV for
the original / refined masses. The ordinary time error dominates there.
These tests establish a mechanism at this aperture, not full convergence.
See ``coupled-independent-in-band-root-balance-20261118.json`` and
``coupled-physical-root-Faraday-crossed-mass-observers-20261118.json``.

Both physical boundary powers have also been integrated separately
on the actual fine 12-direction trajectory. At 0.5 s, +54.0842 MW below
and −138.029 MW above reproduce the assembled work to better than
0.000001 W. The magnetic rate from the *evolution mass* plus these two
powers leaves +0.0083 W. This verifies load integration and the internal
work balance, **not** the independent physical volume energy. The distinction
matters because the older trajectory already showed an independently
measurable magnetic-energy tail. See ``coupled-early-independent-boundary-power-20261118.json``.

The fast patch replay uses geometry-only signed functionals of both
native potentials, the distributed current and the two unsmeared
sheets, checked against the original full-volume histories. The matched
16/24/32 resolved and sharp checks are specified in
``coupled-resolved-checkpoint-plan-20261118.json``. They do not replace
the native ribbon, both-boundary current or full energy measurements.

Ribbons and finite-interval energy on the same history
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

On all 12 field-line ribbons, predict the three held-out instantaneous
defects **and** the three endpoint flux/voltage defects from the
initial measured pattern, the last time-coordinate rate and the
independent steady voltage. No fitted time factor enters. At 32
directions and magnetic degree 256 on the original run the time-only
prediction leaves 66%, 95% and 95% of the physical ribbon RMS defect
at 0.5, 5 and 20 s. The respective maximum absolute remainders are
8.80, 2.43 and 0.127 mV; the measurements and the prediction have
separate signs on each path. On the 192 observer the known sheet
contribution changes the 0.5 s maximum remainder from 0.418 to 8.12 mV,
while its two finest integration rules differ by only 0.00324 mV.
Unlike the boundary harmonic test this one exposes a spatial contribution.
The 24-direction control and signed interval results are in
``coupled-matched-full-ribbon-temporal-profile-20261118.json``.

``observe_coupled_boundary_work.py`` integrates the two physical loads
over each output interval. In the affine time coordinates the boundary
power is :math:`\sum_{ij}c_i c_j\int J_i\cdot E_j\,dS`. Integrate
:math:`c c^T` on the actual exponential: it is not the outer product
of the interval mean. Adaptive time quadrature on the actual histories
checks the independently computed time moments. The energy side uses
the endpoint magnetic states, not either boundary power or a sampled
energy derivative. For the original 32-direction run the surface-rule
change is below 0.00005 J on every boundary and interval. The largest
finer-band signed defect is 355 J. The independently observed
poloidal and mixed energy changes are therefore distinguishable from
work-integration error; this does not prove that the finer band is
complete. The automatically matched refined-mass controls are specified
in ``coupled-physical-interval-energy-plan-20261118.json``.

The small evolution-mass discrepancy has a separate explanation.
For the saved pre-step state :math:`s`, let :math:`r_s=Ws+f` be its
actual steady residual; the drive after the step is :math:`\gamma f`.
The solve evolves :math:`x-\gamma s`. Because the full state is in its
projected space, the time integral of :math:`\gamma x^T r_s` predicts
the remaining energy imbalance, up to the measured tiny nonsymmetry
of the raw mass and numerical integration errors. On the original
32- and refined 16-direction histories, this predicts the measured
+0.0041, +0.0400 and +0.142 J to within 0.00003 J. It does **not**
explain the 61–355 J at the finer independent magnetic cutoff above.
See ``coupled-interval-energy-steady-residual-attribution-20261118.json``.

For the refined trajectories, ``coupled-prospective-full-ribbon-sheet-tail-plan-20261118.json``
specifies a prior signed sheet-flux prediction without reading any
total ribbon residual. ``check_total_ribbon_faraday.py`` compares the
full fields at fixed times and over finite intervals, matching all
observations by trajectory and oriented path. It subtracts each finite
self field at the *observed* degree before adding its native field.
Replaying all 84 previously measured signed values reproduces them
to within :math:`1.7\times10^{-13}` V or Wb, respectively. This tests
the arithmetic, not the physical adequacy of either trajectory.

On the refined 16-direction history, the lower and upper enclosed
currents were also integrated afresh, independently of the magnetic
field. Their volume and sheet components replay the earlier signed
old-plus-change calculation to within :math:`5\times10^{-13}` A or
A/s. Four quadrature combinations measure Ampère on 60 complete
contours in the gap: the worst total-current discrepancy falls from
0.788 to 0.111 mA under shell refinement; at 0.5 s the RMS ratio is
:math:`4.05\times10^{-9}`. Doubling the perimeter order has negligible
effect at these settings. The finite-aperture Ampère check is distinct
from an interface trace: at 0.5 s the whole-footprint RMS normal
current-jump error is 0.0335% of the required jump, and the tangential
electric jump is 0.000121 microvolts/m RMS. See
``coupled-same-trajectory-interior-and-footprint-current-n016-20261118.json``.

Full-state dynamic preparation, 17 November
-------------------------------------------

The executable bridge is ``coupled_dynamics.py``. It uses the current
steady solution's actual source breakpoints, both Poisson inverses and
two independent free-potential spaces. ``coupled_work.py`` prepares the
physical work and its block preconditioner; ``coupled_energy.py``
prepares the complete magnetic mass. Static scalar elimination occurs
only inside the linear-solver preconditioner, never in the evolution
equation. Small physical tests check all blocks against direct boundary
work, including the nonsymmetric Hall contribution.

The first dynamic controls are explicit in
``coupled-dynamic-controls-20261117.json``. They are a baseline, not a
claim that every approximation is converged: the poloidal observer is
degree/radial-order 192/128, and the scalar self-energy auxiliary space
has 192 intervals. Their known higher-resolution controls must be
applied to the resulting solution and rate directions. No physical
current or free-scalar coordinates are removed for this calculation.

Current-work inverse control
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The first full-state work inverse exposed a solver mismatch. Its
current preconditioner approximates the uncondensed CF-plus-DF current
norm, whereas its block factorization needs the current Schur form
after the independent boundary potentials have equilibrated. With
matching scalar spaces, the free DF potential cancels the tied DF
source contribution in this Schur form. This cancellation belongs to
the linear inverse, not to the dynamic magnetic state or energy.

A candidate inverse instead retains the CF source map and weakly
eliminates the free DF scalar in each longitude-averaged load block:

.. math::

   S_m \simeq F_m^T L_m^{-T}
   \left(K_{cc,m}-K_{cd,m}K_{dd,m}^{-1}K_{dc,m}\right)L_m^{-1}F_m.

Here ``c`` and ``d`` denote CF and DF currents, not magnetic modes.
The load blocks retain Hall terms and variable meridional loads.
No pointwise inverse of the grazing impedance, diagonal shift,
singular-value truncation or discarded current is used. Source QR
whitening avoids forming an ill-conditioned current Gram before
factorization; the exact net-current constraint is still imposed.
Longitude averaging is confined to this approximate inverse. The
physical operator and both independent scalar spaces are unchanged.

``coupled-load-schur-preconditioner-p8-m5-20261117.json`` compares this
candidate against the independently assembled physical Schur operator
with 285 current coordinates. For the physical IGRF loads it converges
in 18 GMRES iterations, with relative solution error ``1.34e-11``
against a dense solve. The old inverse did not converge in 640
iterations on that same system. A CF-only scalar-load inverse took
113 iterations. The 645-coordinate control takes 21 iterations and
agrees with its independent dense solve to ``2.30e-11``. The CF-only
scalar-load inverse takes 173 iterations there. These remain small
controls, not evidence of full-size performance or Faraday validity.

Independent dipole tests check the exact symmetric limit, Hall
coupling, sheets, net-current balance and unequal free-potential/source
spaces. They also exposed an aliased two-interval test fixture: a
nonzero closed/log/sheet current has essentially zero CF source on
both represented boundaries. Its directly evaluated CF field norm is
below ``9e-15`` while its lower DF norm is 1.81. The rank-deficient
inverse is now rejected explicitly rather than filtered or shifted.
The workflow test retains all modes and resolves their sources with
four intervals; the independent free-potential trial remains coarse.

Right-preconditioned GMRES now accumulates restart corrections in
physical state coordinates and recomputes the physical work residual
at each restart. This avoids roundoff from applying an ill-scaled
inverse to one large accumulated preconditioner coordinate. The
original tolerance and total iteration budget are unchanged. The
actual residual, not only the iterative estimate, determines success.
``coupled_work.solve_boundary_work`` is shared by the dynamic driver
and a full-size inverse control; it makes no change to ``H`` or ``W``.

The first full-state run exited without a trajectory: its old work
inverse used all 240 iterations and reached only ``2.72e-7`` relative
residual in 2785 seconds. Its first magnetic product, source snapshot
and all evidence remain preserved. The full-size control now rebuilds
the physical work and compares it to that saved work product, using
the saved magnetic product only as an arbitrary right-hand side.
This tests the repaired inverse before another energy preparation.
It is not an imported trajectory or a magnetic convergence check.

That full-size control has completed:
``coupled-full-work-schur-control-20261117.json`` retains all 21,621
current and 206,249 total state coordinates. Its rebuilt work product
is unchanged, and the repaired inverse meets the original ``1e-10``
target in 35 iterations and 407 seconds. The independently recomputed
scaled residual is ``7.45e-11``. Row scaling now uses the CF Schur
norm, so the two runs' raw scaled-residual magnitudes are not identical
physical norms. No state, current, load, energy term or spatial
resolution was changed. The solver control clears the restart; it
does not establish a converged dynamic trajectory or full Faraday law.

The first restart with this inverse stopped **before** energy
preparation. In the new CF-scaled norm, the saved steady state's
recomputed full-work residual is ``7.31e-8``, above the unchanged
``5e-8`` initialization gate. The physical work product is unchanged;
this is not evidence of a new Faraday violation. A same-space steady
re-solve with the original ``1e-10`` target is required, followed by
physical field comparisons. The failed gate and original state are
preserved; its tolerance has not been relaxed.

The condensed steady-correction driver did not supply an accepted
replacement: its recomputed residual worsened from ``1.17e-6`` to
``3.75e-6`` over two saved restart cycles, versus ``1.18e-7`` for the
original state in that same condensed norm. It was stopped with both
checkpoints retained. A targeted full-work correction now uses the
same ``W`` as the dynamics, retains both independent potentials and
accumulates residual corrections in physical state coordinates. This
separates the older condensed-solve numerics from the selected physical
equations. It is not permission to import a failed iterate or relax
the initialization gate.

This correction also gives a direct arithmetic diagnostic. For
``r = W x + f`` and a computed correction ``d``, compare the solver's
recomputed ``r + W d`` with a fresh ``W (x+d) + f``. They are the same
residual for an exact linear action. A difference larger than the
requested solve error therefore identifies evaluation/update roundoff,
not a different boundary equation or insufficient spatial resolution.
The full-work control retains the initial and corrected states,
residuals and inner-solve histories needed for this comparison. Its
target remains the original drive-normalized tolerance, not a changing
normalization by each smaller residual.

That full-work correction completed in 607 seconds including boundary
preparation. Two physical-coordinate updates (nine and four inner
iterations) reduce the drive-normalized full residual from ``7.31e-8``
to ``2.47e-10`` and then ``5.00e-11``. The corrected initialization is
``joined-full-work-steady-20261117`` (state hash
``06d020496148ec87744918c72ed5ecf0433fbbee39193cfcff396f8731530cdb``).
It meets the original ``1e-10`` target with the same equations, spaces
and physical loads. No magnetic mass or Faraday observation was used
to fit the correction.

The matched physical check improves the largest lower surface loop
from 11.75 to 1.16 nanovolts and the upper maximum from 43.56 to
2.70 picovolts. The thirty apex-ribbon RMS decreases from 0.299 to
0.238 microvolts, but the worst ribbon increases from 0.712 to
0.803 microvolts. Retain both outcomes: tighter algebraic closure is
not uniform spatial convergence. The full signed comparison and sampled
field changes are ``coupled-full-work-steady-comparison-20261117.json``.
The older condensed driver and its stopped iterates are not the
initialization used for the next dynamic calculation.

The same corrected state now has both-direction coverage in
``corrected-steady-two-direction-ribbons-20261117.json``.
Thirty longitude-varying ribbons decrease from 1.663/0.635 microvolts
maximum/RMS to 0.151/0.0688 microvolts. The apex results above are
reproduced, with integration changes below ``2.5e-13 V`` in both
families. The physical paths, boundary laws and resolutions are
unchanged; this is not an adjustment fitted to ribbon observations.

The steady-only ``corrected-steady-pointwise-electric-20261117.json``
also compares both reconstructed endpoint components at thirty labels
per chart. It transports the physical lower load with zero magnetic
rate, then compares the independently evaluated other-end load.
Closed-leg relative L2 mismatch decreases from ``9.08e-7`` to
``7.64e-9``. The two cap comparisons remain ``2.25e-7``/``1.97e-7``;
the worst cap point increases to ``7.41e-11 V/m``. This is additional
pointwise evidence, not uniform improvement. Interior longitude-covector
differences approximately halve as the sampled offset halves, but
these are finite separations of 106--1006 km, not exact interface
traces. Equal differences at two interior heights follow from steady
covector transport itself and are not an independent Faraday test.

Time response and its independent defect
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a constant drive step the temporal solver writes
``x = x_infinity + V z`` and uses

.. math::

   V^T H V\,\dot z + V^T W V\,z=0,
   \qquad
   V\subset\operatorname{span}
   \{y_0,W^{-1}Hy_0,(W^{-1}H)^2y_0,\ldots\}.

This rational response-space approximation reuses each expensive
magnetic-energy product. It neither truncates the spatial model by an
SVD nor statically equilibrates potentials. The original raw mass and
Hall work are projected, without symmetrization or eigenvalue clipping.
Increasing the temporal space is a separate convergence control.
The positivity diagnostic uses the symmetric part of the numerical
mass, because it defines ``x.T H x``. The raw matrix still determines
the evolution, and its reciprocity defect remains separately reported.
Passing one triangle of a nonsymmetric matrix to a symmetric eigensolver
would check neither that energy nor the original operator. Tests include
both false rejection and false acceptance under that older diagnostic.

Exact initial magnetic continuity does not imply an exact initial
magnetic rate in a finite temporal trial. For the homogeneous
displacement equation and an initial value :math:`y_0` contained in
the columns of :math:`V`, the full initial residual is

.. math::

   R_0=\left[I-HV(V^THV)^{-1}V^T\right]Wy_0.

The projected residual :math:`V^TR_0` vanishes, but :math:`R_0` need
not. Thus an accurately represented steady starting field can still
have an inaccurate post-step derivative. The saved full residual and
independent boundary-normal and ribbon checks must test that error;
neither an exact small exponential nor a good energy balance removes
it. The actual run also retains the separately measured steady
initialization defect. No derivative is overwritten to impose a
boundary result.

Changing the projection to minimize the reported row-scaled residual
is not a physical repair. In the *same* 24-direction space the initial
residual could be reduced from 2.94 to 0.00273 that way. Yet the new
evolution admits instantaneous unforced magnetic-energy growth; at
eight directions its independently observed worst initial ribbon error
is 66.1 V instead of 14.1 V. We retain the magnetic Galerkin equations
and refine their trial space. See
``coupled-temporal-projection-choice-20261117.json``.

For constant post-step forcing, there is also a check that needs no
magnetic rate. On each fixed, oriented ribbon compare

.. math::

   \Phi_B(t_b)-\Phi_B(t_a)
   + (t_b-t_a)\oint E(\bar x,\gamma)\cdot d\ell = 0 .

Here :math:`\bar x` is the exact interval mean of the *computed*
reduced trajectory. The loads are affine, so their voltage at this
mean is the exact time-mean voltage for that trajectory. Both magnetic
fluxes come from the full fields at the saved endpoints. This measures
an accumulated mismatch in webers on individual intervals; it cannot
replace an instantaneous check, where opposite errors cannot cancel
in time. The driver is ``scripts/tools/check_coupled_flux_change.py``.

The reported defect is the **full-space** ``H V zdot + W V z`` plus
the saved steady residual, not merely its projected rows. A small
dense exponential is exact only for that projected temporal system.
Its norm is also part of the diagnostic definition. The first repaired
direction reports 4833 at zero seconds rather than the old run's 0.461,
but ``coupled-first-direction-common-norm-20261117.json`` evaluates both
stored defects with the same CF-Schur scaling. They agree to ``3.9e-10``
relative at zero seconds; their single-direction decay rates agree to
``1.1e-10`` relative. This change in reported magnitude is not a new
physical discrepancy. Neither one-direction approximation is accepted;
further directions and independent field observations remain necessary.
Krylov exponential approximation is an established numerical approach;
see `Hochbruck and Lubich (1997)
<https://doi.org/10.1137/S0036142995280572>`_. The particular full-state
composition is checked here against independent small dense solutions.

The read-only ``check_coupled_trajectory.py`` audit reuses the saved
``V`` and ``H V`` products to check initial continuity, state/rate
reconstruction and successive temporal refinements. It also distinguishes
the raw magnetic pairing from the quadratic-energy derivative:

.. math::

   P_H=x^T H\dot x,\qquad
   \frac{d}{dt}\frac12 x^T Hx
   =\frac12\left(x^T H\dot x+\dot x^T Hx\right).

Their numerical difference is reported, not absorbed into a changed
mass or evolution. Independent analytic tests include both symmetric
and deliberately nonsymmetric operators. This audit is inexpensive
and algebraic; the separate magnetic-field energy and Faraday observers
are still required.

The corrected-seed histories ``trajectory-004`` and ``trajectory-008``
are now saved. The latter's initial-state difference in the recorded
state norm is ``3.17e-17`` and its mass reciprocity defect is
``4.93e-14``. Its full-equation residuals are ``230.63, 156.68,
54.43, 11.33`` at ``0, 0.5, 5, 20 s`` in the explicit CF-Schur
scaling. They are not physical Faraday percentages. The projected
energy balance is near roundoff despite these unresolved full-space
defects; it must not be used as dynamic acceptance.

``coupled-equilibrated-temporal-response-n008-20261117.json`` also
compares the histories in the computed magnetic norm
:math:`\|v\|_H^2=v^T H v`. The total-field changes after zero seconds
are 0.340, 0.773 and 0.293 percent. Relative to the response alone,
they are 12.2, 5.83 and 1.83 percent. The rate changes at all four
times are 13.0, 11.3, 10.6 and 22.5 percent. These are refinement
changes, not error bounds; this norm uses the saved mass rather than
an independent field integral. The existing checkpoint audit now
reports state, response and rate norms separately, with analytic tests.

Independent magnetic and local Faraday checks have completed on the
four-direction history; its local Faraday defects remain large. The
same degree/radial-order 192/128 observations have now completed
on dimensions 8 and 16. The sixteen-direction trajectory and its
independent field and Faraday observers have completed.
The maximum ribbon defects at ``0, 0.5, 5, 20 s`` change from
``24.25, 19.39, 0.396, 1.854 V`` to ``14.09, 9.57, 3.328, 0.692 V``.
This is not uniform convergence: the five-second value becomes worse.
The matched report is
``coupled-temporal-physical-comparison-n004-n008-20261117.json``.
The subsequent eight-to-sixteen comparison improves the maxima at
all four fixed times. Ribbon maxima decrease from
``14.094, 9.575, 3.328, 0.692 V`` to
``0.5560, 0.3080, 0.1462, 0.01438 V``; boundary-patch maxima decrease
from ``2.779, 1.888, 0.6557, 0.1365 V`` to
``0.6231, 0.2485, 0.1167, 0.01845 V``. These are raw physical
defects, not profile-subtracted values. Current and current-rate
balance defects remain below ``0.906 mA`` and ``0.583 mA/s`` on
these patches. The report
``coupled-temporal-physical-comparison-n004-n008-n016-20261117.json``
records unchanged paths, source hashes, signed-source reports and
the initial electric-path quadrature comparison. These sampled maxima
do not establish continuous-time or spatial convergence.

The separate sixteen-direction electric-path control now compares
orders 24, 48, 96 and 192 without changing any field or rate. The
96-to-192 maximum change is below ``6.5e-18 V/m`` on closed lines
and ``4.4e-13 V/m`` on cap lines. The remaining endpoint mismatch
still reaches ``3.275e-6`` and ``5.142e-6 V/m``, respectively.
Thus the earlier 24/48 difference did need resolution, but it was
not the dominant remaining endpoint defect. This is convergence of
the fixed finite-band line integral, not the magnetic representation
or temporal response. The complete per-time comparison is
``coupled-electric-path-refinement-n016-20261117.json``.
At zero seconds,
every temporal trial retains the same steady magnetic state and hence
the same post-step boundary electric field. On a fixed ribbon, any
change of the Faraday defect between these trials therefore comes from
the magnetic rate, not a changed load or physical path. This is a
direct temporal control, not yet an explanation of every earlier
spatial discrepancy. The separate ribbon-only quadrature control
reuses the already converged electric integrals and leaves the fields
unchanged.

The four-direction physical defects also predominantly share the
time profile of its unmet full ODE. This has a specific algebraic
explanation, not an additional physical assumption. With
:math:`K=W^{-1}H`, exact Arnoldi products give

.. math::

   K V_m=V_m T_m+v_{m+1}h e_m^T,
   \qquad
   H V_m\dot z+W V_m z=c\,\dot z_m(t),

where :math:`c` is a fixed full-space vector after Galerkin projection.
The small equilibrium and inexact-inverse defects are retained
separately, not set to zero. The recorded four/eight-direction products
match this profile identity to ``1.1e-7``/``1.7e-6`` relatively.
An independent dense test with a nonsymmetric Hall load verifies it.

``coupled-faraday-time-profile-n004-20261117.json`` uses the full ODE
residual's time profile to decompose the observed voltages. The remaining
part is 0.44 percent of the patch-defect norm and 0.39 percent of the
ribbon-defect norm over these paths and times. Its largest ribbon value
is still ``0.124 V``. This is evidence of a dominant temporal limitation,
not proof that this entire common component is temporal error or that
the remainder is purely spatial. No value is subtracted from the
reported Faraday tests. The fixed-path temporal comparison remains
essential; the diagnostic cannot establish formulation validity.

The five-second comparison also illustrates why one small temporal
defect is insufficient. ``coupled-temporal-defect-zero-times-20261117``
locates a zero of the four-direction defect profile at ``4.7707 s``;
five seconds happens to be close to that cancellation. In the
eight-direction trial, the corresponding zeros move to ``2.3681``
and ``13.9810 s``. No observation time is moved to exploit these zeros.
The effect explains the nonmonotone temporal comparison without
certifying either trajectory or excusing its independent spatial
remainder. Acceptance must cover a time interval, not a convenient
single timestamp.

The magnetic observer's current-sampling array is preallocated and
transformed in place rather than copied several times. A workflow
regression checks exact agreement with the former transform; neither
representation nor quadrature was changed to fit the memory budget.

Initial magnetic continuity and initial-rate accuracy are separate
checks. A 512-mode analytic decay test preserves the exact initial
state at every response-space size, while the initial full-equation
defect decreases from ``1.07e-3`` at dimension 8 to ``5.92e-10`` at
dimension 48. At dimension 16 the defect is already below ``7.1e-9``
at 0.5 seconds but remains ``8.62e-5`` at zero. This test does not
estimate the IGRF error. It demonstrates why later-time convergence
cannot certify an initially unresolved rate, even with an exact
exponential in the small projected system. No startup field, drive,
rate or physical coefficient is adjusted to force agreement.

``coupled-equilibrated-temporal-response-n016-20261117.json`` compares
the completed twelve- and sixteen-direction histories. The magnetic
rate changes are 1.02, 0.554, 0.726 and 0.830 percent at the four
fixed times, versus 4.14, 2.92, 4.79 and 8.14 percent in the previous
refinement. After zero seconds, total-state changes are 0.0220,
0.0171 and 0.00852 percent; response-only changes are 0.788, 0.129
and 0.0531 percent. These computed-mass norms are not independent
field-error bounds. The full scaled ODE defects remain 14.41, 6.06,
1.40 and 0.368, so neither a small state change nor the projected
energy balance establishes dynamic acceptance.

At dimension sixteen, the component not sharing the full-ODE
residual's dominant time profile becomes more important: 11.1 percent
of the patch-defect norm and 33.3 percent of the ribbon-defect norm,
with maxima ``0.07093 V`` and ``0.1801 V``. This is not a newly
identified physical term. The eight-direction native-field controls
below isolate substantial reconstruction error in this remainder;
those controls must be repeated on the final history before assigning
its remaining discrepancy to temporal or spatial approximation.

The interval audit ``coupled-temporal-interval-refinement-20261117``
evaluates the same reduced exponentials at 2,401 times over 0--20 s,
including a fine early-time logarithmic grid. It reuses saved physical
``H V``/``W V`` products; a thin QR evaluates the full scaled defect
without cancellation in a Gram norm. All four saved times reproduce
their recorded states, rates and full defects. The largest rate
refinement changes over the grid are 34.2, 8.39 and 1.87 percent for
4-to-8, 8-to-12 and 12-to-16 directions. The last peak is at 11.8 s,
between the four original sample times. These are sampled maxima,
not certified continuous-time error bounds. The largest full ODE
defect still occurs initially in each of these four trials.

Every completed direction has its own immutable checkpoint. Resuming
with a larger dimension retains those magnetic products; the input and
source manifest must match. Each completed refinement has an immutable
``completed-NNN.json`` record; the requested output is the latest
summary. Large source geometry and shell metrics use read-only NPY
scratch, not lower precision or fewer quadrature points. Scratch is
removed on normal exit or Python exception; trajectories and validation
evidence are outside it and retained. Independent boundary, current,
ribbon and volume-energy observations remain necessary on the same
saved trajectory. Numerical energy balance alone cannot establish
full Faraday consistency.

Independent observations of the full-state trajectory
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``scripts/tools/observe_coupled_electric.py`` uses the existing
``ribbon_electric_field_operators`` to reconstruct ideal electric
fields on the actual traced legs. Its two pieces are the transported
instantaneous lower load and the complete magnetic-rate ribbon term,
not a static background and a separately fitted response. Independent
analytic tilted-dipole tests exercise both transverse components,
reversed paths, zero-length paths and the full observation workflow.
The observer compares upper endpoint loads, the two closed-leg apex
fields, and finite-offset interior interface covectors. Positions,
actual separations and physical units are retained. Satisfaction of
the two along-line equations is a construction, not an independent
validation: seed surface Faraday, magnetic solenoidality, other-end
loads and interface transmission must still agree. This observer runs
separately once the hash-linked magnetic trajectory exists; it is not
part of the already launched automatic pipeline.

A deliberately inconsistent tilted-dipole control uses ``E=0`` and
``Bdot=B0``. It has zero flux through every along-field ribbon and
therefore perfectly matching reconstructed endpoint electric fields,
yet a nonzero normal magnetic rate on transverse surfaces. The tests
verify this counterexample on both legs of closed and upper-connected
lines. It demonstrates why ribbon agreement, ideality and magnetic
solenoidality alone cannot certify Faraday: the starting surface check
is essential, not a redundant validation metric.

The interior transmission check has a useful conditional identity.
On a fixed smooth portion of the separating surface, use common
coordinates :math:`x(v,s)` with :math:`x_s` along :math:`B_0`. Let
:math:`e_v=E\cdot x_v`, :math:`e_s=E\cdot x_s`, and let brackets
denote the difference of the two one-sided traces in this same chart.
Ideality gives :math:`e_s=0`. Pulling Faraday's law back to the
surface gives

.. math::

   \partial_s[e_v]
   =-\partial_t[\,b\cdot(x_s\times x_v)\,].

Thus continuity of the normal magnetic trace makes the tangential
electric mismatch constant along a separating field line. A zero
footpoint mismatch then propagates along that line; normal electric
jumps are not prohibited. Conversely, normal magnetic continuity alone
does not remove a nonzero, constant tangential mismatch. The symbolic
evolving-sheet test includes precisely such an incompatible extra
tangential field.

This deduction assumes fixed conforming geometry, compatible one-sided
traces, and the two bulk Faraday equations. It is not a reconstruction
theorem at the logarithmically singular footprint or grazing endpoint.
Finite-offset samples and finite-band magnetic fields do not establish
the exact traces automatically. Check normal magnetic transmission and
footprint surface Faraday separately before invoking the identity.
The usual finite-field tangential continuity condition follows directly
from `Faraday's integral law
<https://web.mit.edu/6.013_book/www/chapter1/1.6.html>`_; the
field-line-coordinate identity above is its local application here,
not an assumption about displacement current or an added interface law.

``scripts/tools/observe_coupled_fields.py`` reads the value and ODE-rate
exports from an immutable ``trajectory-NNN`` checkpoint. It applies the
verified separable current map one sphere at a time and compares the
reconstructed field's curl with direct physical-source integration at
independent radii. It observes
both magnetic boundary potentials by values and gradients, and retains
the upper particular-current trace subtraction. Direct finite-band
volume energy includes the lower ball and all mixed terms. Its result
is explicitly a finite-band observation, not the complete mass used by
the evolution or proof that its harmonic tail is negligible.

The observer also integrates ``J.E`` directly from both physical loads
on its own surface quadrature, retaining the affine drive and all
current/free-potential cross terms. Here ``J`` is the lower sheet
current or upper ``g``; positive power leaves magnetic storage.
It uses the chosen boundary order and twice that order, with fixed
longitude sampling. Saved assembly power, observation power, their
difference and the order change are all reported. The energy balances
use the finer independent power, not the solver's saved integral.
Longitude refinement remains a separate control, and an order change
alone is not a certified integration-error bound. Analytic sphere
integrals check the area factor, Hall cancellation, drive and exclusion
of current-rate columns from power.

On the corrected initialization, the separate
``corrected-steady-boundary-power-20261117.json`` control changes
meridional order 12 to 24 at 288 longitudes, then doubles longitude
sampling to 576. The lower and upper powers are respectively
``+51.632387902 MW`` and ``-51.632387895 MW``. Each refinement changes
them by less than ``5e-8 W``. The net ``0.00676335 W`` agrees with the
assembled steady-work pairing to within ``8.4e-7 W``; normalized by
the sum of absolute powers it is ``6.55e-11``. Thus work quadrature is
not a material error in this state's global energy balance. This is
not an error bound for the dynamic rates, a local Faraday check, or
evidence that the magnetic-energy tail is resolved.

``scripts/tools/observe_coupled_energy.py`` completes the three self
sectors on the **same** saved trajectory, retaining the finite observer's
poloidal/current/potential and two-boundary mixed terms:

.. math::

   G_{\rm completed}=G_{\rm finite}
     -G_{\chi,\rm finite}-G_{U,\rm finite}-G_{T,\rm finite}
     +G_{\chi,\rm full}+G_{U,\rm full}+G_{T,\rm full}.

Each Gram matrix pairs the actual saved states and ODE rates. Exact
knot insertion and Fourier padding preserve both total scalar traces;
the upper particular-current subtraction is **not** repeated in its
self energy. The native toroidal observer integrates all volume/sheet
cross terms one sphere at a time. It compares physical gradient energy
with source work and reports independently recomputed Poisson defects
and net current. Radial Ampere supplies the retained toroidal field
directly, avoiding an unnecessary poloidal Green calculation.

This contracts to the saved physical fields before preparing integrals;
it neither builds another full-state mass nor modifies the trajectory.
Raw reciprocity, the quadratic energy derivative, independent boundary
power and the difference from the saved mass action remain separate.
The baseline controls match the evolution. The proposed refined
controls increase **both** meridional and longitude auxiliary spaces,
as well as their quadrature and radial resolution. They are recorded
in ``coupled-energy-observation-baseline-20261117.json`` and
``coupled-energy-observation-refined-20261117.json``. These observations
have completed at baseline on dimensions eight and sixteen. The earlier
completed observation gives an energy-rate plus boundary-power
balance of ``0.00812--0.00956 W`` against energy rates of
``0.935--95.5 MW``. Its reconstructed rate agrees with the saved
mass action within ``1.41e-5 W``. This checks accumulation and
self-sector bookkeeping against independently evaluated boundary
power, but reuses the mass's fractional-sphere and Poisson identities.
It is not an independent proof of the magnetic representation.
The matching sixteen-direction observation completed in 8541 seconds.
Its balance is ``0.00812--0.00956 W`` against rates of
``0.932--95.5 MW``; the rate differs from the saved mass action by at
most ``1.99e-5 W``. The report is
``coupled-equilibrated-energy-baseline-20261117.json``. The same
independence and approximation qualifications apply to this history.
Coordinated auxiliary refinement remains necessary; neither this
balance nor its refinement bounds the remaining poloidal-current/mixed
harmonic tail or establishes a converged evolution with a refined mass.

Independent tests cover scalar values/rates in distinct nested spaces,
dense fractional-Laplacian spectra, analytic volume/sheet mixed energy,
constant-potential gauges, retained harmonic self terms, and rejection
of an unrelated trajectory. No positivity clipping or fitted power
balance is used. The scalar tail estimate bounds only the omitted
resolvent integration tails, not every numerical error.

A separate analytic bound controls the pure-potential mutual and
reflection tails after completing both self forms. For one real
harmonic normalized by :math:`\int Y_{\ell m}^2\,d\Omega=1`, set
:math:`\rho=a/R<1`. Its gap-plus-lower-ball energy form, without the
common dimensional factor, is :math:`S_\ell+C_\ell`, where

.. math::

   S_\ell&=\frac{a\ell(\ell+1)}{2\ell+1}\chi^2+R\ell U^2,\\
   C_\ell&=\frac{a\ell^2}{2\ell+1}\rho^{2\ell+1}\chi^2
            -2a\ell\rho^\ell\chi U.

Normalize the two coordinates by their diagonal self energies. The
off-diagonal coefficient is
:math:`-\rho^{\ell+1/2}\sqrt{(2\ell+1)/(\ell+1)}` and the reflection
coefficient is :math:`\ell\rho^{2\ell+1}/(\ell+1)`. Consequently,
for arbitrary value/rate traces :math:`v,w`, the omitted degrees
:math:`\ell>L` obey

.. math::

   |C_{>L}(v,w)|\leq
   \left(\sqrt{2}\rho^{L+3/2}+\rho^{2L+3}\right)
   \sqrt{S(v,v)S(w,w)}.

No positivity assumption about the cross term is needed. The
continuum self norm also satisfies
:math:`S(v,v)\leq(a/3)\|\nabla_\Omega\chi\|^2
+(R/2)\|\nabla_\Omega U\|^2`; constant gauges contribute zero.
Independent radial integration checks the full signed mixed forms
at degrees 1, 4, 12 and 32. The energy-observer suite passes all
13 tests in ``coupled-potential-energy-tail-contract-20261117.xml``.

On the unchanged sixteen-direction history, two direct scalar-gradient
quadratures agree within ``3.5e-15`` relatively. With those numerical
norms the degree-192 pure-potential tail estimate is below
``9.47e-26 W``. The analytic inequality is a continuum bound; these
dimensional estimates use numerical integrals, not certified interval
bounds. ``coupled-potential-mutual-tail-bound-n016-20261117.json``
preserves the executed calculation and inputs. **This does not bound
current/potential work, poloidal-current energy, local fields or
Faraday.** It removes one specific energy tail from the plausible
causes without claiming the whole energy representation is converged.

The toroidal field and its ribbon flux can also be observed without
the harmonic cutoff. ``observe_native_ribbon_flux.py`` solves the same
physical shell source equation and uses the exact identities

.. math::

   -\Delta_S\psi=j_r,\qquad
   \mathbf b_T=-\mathbf n\times\nabla_S\psi
       =\nabla\times(\psi\mathbf n),\qquad
   \dot\Phi_T=\oint\dot\psi\,dr.

These are benchmark units with :math:`\mu_0=1`. Spherical boundary
arcs contribute zero; the remaining paths are the **actual traced
field-line legs**, parameterized by radius. They are not radial
conducting lines. Their shared labels select the correct joined-chart
potential at each radius. A radius-dependent gauge cancels around the
closed perimeter. Splitting at each closed apex and substituting
``r=hi-s^2`` resolves turning points without endpoint offsets.

Analytic tests cover a constant dipole FAC, an independent separating
sheet, their mixed columns, logarithmic currents, a non-axisymmetric
degree-two field, and the Cartesian perimeter identity in both ribbon
directions. The observer evaluates only occupied charts using their
actual knots. The frozen shared sparse evaluator does not yet support
an empty chart selection; its full-sphere assembly is unaffected.
Consolidating that off-grid evaluation is a post-run cleanup, not a
change to the active solve. The focused observer suite passes 47 tests
in ``native-toroidal-ribbon-contract-tests-20261117.xml``.

The first same-trajectory control is at dimensionless radius 1.25 on
the eight-direction history. Refining the native auxiliary space from
256/80 to 384/104 intervals/Fourier order, with its quadrature, changes
the ribbon-flux-rate density by at most ``5.28e-10`` V per unit
dimensionless radius. Its largest difference from the degree-192
observer is ``1.386`` in those same units. Directly integrating the
current at this radius instead of radially interpolating it changes
that density by at most ``1.56e-9``; source-quadrature refinement changes
it by at most ``4.78e-12``. Increasing the direct harmonic band to 384
reduces the largest difference to ``0.2734``. These controls isolate
an angular representation error in this toroidal observation, not an
error in the evolved equations or radial source interpolation.

The reports are ``coupled-native-toroidal-shell-n008-20261117.json``
and ``coupled-toroidal-band-isolation-n008-20261117.json``. These are
**integrand** comparisons, not integrated Faraday discrepancies or
uniform error bounds. The streamed full-ribbon control has completed
at radial orders 8/16 with 64 auxiliary meridional intervals. Their
largest voltage change is ``4.51e-5 V``. The comparison uses the
previously refined order-192 poloidal flux and unchanged endpoint E;
only the toroidal observation changes. At five seconds, the component
not sharing the independently determined full-ODE residual time profile
falls from ``0.2270`` to ``0.01758 V``. The entire remainder is kept;
this decomposition does not subtract a defect from the physical test.

The total initial maximum **worsens slightly**, from 14.091 to
14.109 V. Most of that discrepancy shares the unfulfilled temporal
equation's profile; the temporal history remains unaccepted. The signed
results and raw/profile-separated voltages are in
``coupled-native-toroidal-ribbon-comparison-n008-20261117.json``.
The 32/64/128-interval shell controls help select an efficient observer,
but do not establish a uniform auxiliary-space error bound for the
complete paths or a later trajectory. This does not complete the
unretained poloidal/potential field or validate the evolution.

``observe_native_boundary_flux.py`` applies an analogous identity to
each boundary potential's own self field. With :math:`L=-\Delta_\Omega`,

.. math::

   F_\chi=(1+4L)^{-1/2}\chi,\qquad
   F_U=\frac{2}{\sqrt{1+4L}+1}U,
   \qquad
   A_\chi=\widehat r\times\nabla_\Omega F_\chi,\quad
   A_U=-\widehat r\times\nabla_\Omega F_U.

The first vector potential is evaluated at the lower sphere and the
second at the upper sphere. These signs follow from the adopted
:math:`b=\nabla\psi` convention: their normal harmonic coefficients
are :math:`-\ell(\ell+1)\chi/[a(2\ell+1)]` and
:math:`\ell U/R`. The existing self-energy work is :math:`rKF` in
both cases. A joined Poisson solve therefore recovers the flux scalar
from that work, up to an irrelevant constant. The fractional solve
retains the constant; the final Poisson gauge does not impose a
physical polar boundary condition.

Analytic degree-one/two solid harmonics check oriented perimeter flux
against independent normal-field area integrals on both hemispheres,
including lower separator-crossing patches. A separate generalized
Laplacian spectrum checks the fractional function. All four tests pass
in ``native-boundary-flux-refined-contract-tests-20261117.xml``.
The first twelve-interval manufactured-field trial missed the strict
lower flux tolerance; twenty-four intervals pass without relaxing it.

The same-trajectory controls replace only the finite-band self flux at
the observed boundary. Electric circulation, ODE rates, all current
fields and the other-boundary/reflection contributions are unchanged.
This reuses the self-energy primitive; it is not an independent test
of that primitive on arbitrary fields. Its physical tests and auxiliary
refinement must accompany the comparison. In particular, this boundary
control does **not** supply a matching complete interior continuation
or establish full Faraday consistency.

Both baseline controls have completed on the unchanged eight-direction
history. At five seconds, the lower-boundary component not sharing the
full-ODE residual's temporal profile falls from 89.54 millivolts to
4.91 microvolts. The upper counterpart falls from 0.248 millivolts to
5.69 microvolts. The complete initial maxima remain 1.947 V below and
2.779 V above; both the complete defects and their signed components
are retained. The path-order changes are below ``3.1e-14 V``, but
this does not bound fractional-operator auxiliary-space error. The
coordinated 384-interval/higher-longitude controls have completed.
See ``coupled-native-boundary-self-comparison-n008-20261117.json``.

The upper refinement has completed: 192/96 intervals/Fourier order
becomes 384/128, while quadrature and shifted-solve accuracy are also
increased. The largest native flux change is 22.0 nanovolts, compared
with the original 0.425 millivolt harmonic/native difference. Its
nonmatching temporal-profile remainder remains 5.70 microvolts.
``coupled-native-upper-self-refinement-n008-20261117.json`` records
the signed changes. This controls these fixed upper-boundary patches,
not every field value or the lower/interior contributions.

The matching lower refinement, 192/88 to 384/112 intervals/Fourier
order with finer quadrature and shifted solves, changes the flux by
at most 182 nanovolts. Its nonmatching-profile maximum remains
4.91 microvolts. Both refinements and their distinct controls are in
``coupled-native-potential-auxiliary-refinement-n008-20261117.json``.
They concern dimension eight, not an error bound for later rates.

An additional control reuses those two native self potentials only
on the existing ribbons' endpoint arcs. With the earlier native
toroidal flux, its largest nonmatching remainder decreases from
17.58 to 0.201 millivolts; the full initial maximum remains 14.113 V.
``coupled-native-potential-ribbon-arcs-n008-20261117.json`` preserves
the signed boundary-arc changes and all paths. This isolates an
endpoint observation error, not a new boundary condition. It is
explicitly **not** a completed continuous volume reconstruction:
the poloidal interior, other-boundary and current contributions
still use their finite-harmonic observations. Native toroidal
auxiliary/radial uncertainty and the remaining poloidal tail must
also be controlled on the final trajectory.

The same baseline controls have now completed on dimension sixteen.
``coupled-native-sector-comparison-n016-20261117.json`` retains every
signed boundary/ribbon value and both full and diagnostic residuals.
Native toroidal flux alone reduces the largest nonmatching-profile
remainder from 180 to 14.0 millivolts; including each boundary's own
potential-self endpoint arc reduces it further to 0.175 millivolts.
The combined full ribbon maxima at 0, 0.5, 5 and 20 seconds remain
0.5741, 0.2416, 0.05569 and 0.01464 V. Nothing is subtracted from
the physical Faraday test. The endpoint-arc record is
``coupled-native-potential-ribbon-arcs-n016-20261117.json``.

The upper auxiliary refinement on this exact history has completed:
the largest flux change is 51.4 nanovolts, while the full upper-boundary
Faraday maximum remains 0.2476 V. This auxiliary space is therefore
not its dominant error on the tested patches. The matching lower
refinement has also completed: its maximum flux change is 162 nanovolts
against a complete Faraday maximum of 0.6984 V. The signed comparison
is ``coupled-native-lower-self-refinement-n016-20261117.json``.
At fixed radial order
16, coordinated native toroidal auxiliary refinement changes the
ribbon flux by at most 79.0 microvolts. The complete order-16 values
are preserved in
``coupled-native-toroidal-auxiliary-refinement-n016-q16-20261117.json``.
The parent report has now completed radial order 32: the additional
radial change is at most 32.7 microvolts. The original history's
complete native-sector ribbon maximum remains 0.574 V.
Neither finite difference is a certified global error bound.
Separately,
``coupled-coordinated-observation-refinement-20261117.json`` increases
angular/radial reconstruction from 192/128 to 256/192, together with
source, boundary, Green and energy quadrature. Its physical Faraday
observation and reconstruction have both completed. The initial
maximum patch defect worsens from 0.623 to 0.676 V, while the ribbon
maximum changes from 0.556 to 0.549 V. The largest ribbon
path-quadrature change at the finer band is 41.7 microvolts, so the
coarser band's much smaller quadrature difference must not be reused
as its error estimate. Signed results on all 28 patches and 12 ribbons
are in ``coupled-completed-observation-controls-n016-20261117.json``.
This coordinated comparison keeps
the state and rate fixed to isolate field/energy observation error;
it is not yet a re-solve with a refined mass. Completed native-sector
Grams may be reused only with the identical trajectory and physical
definitions when comparing the two finite-band observations.
The reuse control reproduces the completed dimension-eight energy
rates exactly and rejects a different trajectory before writing a
report. The matching dimension-sixteen comparison has completed in
34 seconds, without repeating the unchanged native self-sector
integrals. At 0, 0.5, 5 and 20 seconds, the energy-rate changes are
respectively 127.339, 116.622, 49.156 and 2.074 W: 1.33--2.23 parts
per million of the corresponding rate. The refined physical energy
balances are 127.347, 116.631, 49.165 and 2.084 W. See
``coupled-energy-band-refinement-n016-20261117.json``. These finite
differences isolate retained poloidal/current/mixed energy accuracy
on the saved fields. They do not bound every coefficient-work vector,
complete native auxiliary refinement, or establish local Faraday.

The full eight-sample energy Gram is too ill-conditioned to turn those
pairings into a dependable all-directions refinement bound: its
normalized condition is about ``9e15`` and the generalized Cholesky
step fails. This is reported, not regularized. On the explicitly
different span of the initial state and the 0-, 5- and 20-second
rates, the condition is 373 and the largest measured relative energy
change is ``9.23e-6``. See
``coupled-energy-span-refinement-n016-20261117.json``. A future
whole-trial mass comparison should use independent response directions,
not nearly coincident trajectory samples. Native auxiliary refinement
has now started on the same sixteen-direction history; it cannot
automatically validate the later thirty-two-direction trajectory.

A separate instantaneous compatibility control holds the saved
magnetic rate fixed and solves the unchanged physical work equation:

.. math::

   r=H\dot x+Wx+f,\qquad W\delta x=-r,\qquad
   x_\star=x+\delta x.

The boundary laws evaluated on :math:`x_\star` are then compared with
the independently reconstructed, unchanged magnetic flux rate. No
Faraday observation supplies this solve's right-hand side. This tests
whether the full discrete evolution equation implies the observed
induction balance, without relying only on matching temporal profiles.
It is **not** a repaired trajectory: the original initial condition is
not preserved, and one compatible state/rate pair does not establish
a common time history or convergence. The saved trajectory and frozen
numerical sources remain unchanged.

The initial-rate control has completed in 1548 seconds. The 39-iteration
work solve meets the original ``1e-10`` target; its recomputed final
defect relative to the full forcing is ``2.07e-10``. Native-sector
observations reduce the lower/upper patch maxima from 0.6984/0.2476 V
to 91.1/3.26 microvolts, and the ribbon maximum from 0.5741 V to
0.2875 millivolts. These are complete observed residuals for the new
instantaneous pair, not temporal-profile remainders. Without the
native-sector observations, finite-band patch/ribbon maxima remain
0.140/0.378 V. Both comparisons are preserved in
``coupled-instantaneous-work-compatibility-n016-20261117.json`` and
``coupled-instantaneous-native-compatibility-n016-20261117.json``.
This supports the temporal and observation-error diagnosis but does
not validate the original history. In particular, the state correction
is not small in the solver's work-scaled coordinate norm (1.35 times
the old state's norm); that coordinate norm is not magnetic energy.
Ribbons still use finite-band interior poloidal/current contributions.
The completed toroidal auxiliary/radial refinement changes this
compatible pair's maximum ribbon defect from 0.2875 to 0.3685
millivolts; the improvement over the original history survives, but
the small discrepancy is not monotonically converged. The unchanged
rate makes this flux substitution a valid observation refinement,
not permission to substitute the new state for the original history.

A separate simplification control accumulates the shifted-solve
coefficients before applying the fixed stiffness or mass action:
:math:`\sum_i w_i Kx_i=K\sum_i w_i x_i`. The forward sum directly
supplies :math:`F`, so a future shared implementation can provide both
physical vector potential and energy work without the observer's second
Poisson inverse. ``resolvent-trace-accumulation-control-20261117.json``
checks both forward and adjoint work on the actual IGRF metric, including
a constant gauge, against the unchanged implementation and an independent
dense spectrum. Nonconstant work changes are below ``4.7e-14`` in norm,
for work norms 11--26. These are small numerical controls, not full-size
performance measurements. The candidate is **not adopted** while the
frozen calculations are running; their sources and results are unchanged.

A second isolated evaluation-order control contracts the geometry's
Fourier series on whole longitude rings rather than repeating each
mode array at every point. It uses the same traced polynomial and all
three coordinate derivatives. On eight 49,920-point closed/cap grids,
including both exact endpoint angles and varying along-line labels,
positions and full Jacobians are bitwise identical. The local timing
ratio is 4.88--7.79; this is not a full-observer speedup estimate.
``tensor-jacobian-evaluation-control-20261117.json`` retains the
candidate and results. It is also **not adopted** during the frozen
batch. These are prospective numerical simplifications, not new
physical approximations or reasons to skip the remaining checks.

``scripts/tools/observe_coupled_faraday.py`` requires that magnetic
observation's trajectory hash to match its electric-field input. It
checks both boundary surface loops, separator-crossing patches, volume
and sheet current flux, and closed/cap field-line ribbons. Current
balance is reported separately for the states and their ODE rates,
including the separator-crossing sheet flux. The saved
rates supply magnetic flux rates; no temporal differencing, fitted
electric field or evolution-matrix row supplies either side.
Both transverse ribbon directions are checked: varying apex radius at
fixed chart longitude, and varying chart longitude at fixed apex
radius. The latter was missing from the original observer. One family
alone cannot establish both covariant components of electric mapping.
Independent tilted-dipole fields with nonzero flux in each direction
check the orientation and both ionosphere/upper endpoint paths.
On the preserved 64/56 equilibrium, thirty longitude-varying ribbons
have maximum/RMS steady mismatches of 1.663/0.635 microvolts. The thirty
original apex-varying ribbons have 0.712/0.299 microvolts. The largest
order-12 to order-24 changes are below ``2.6e-13 V``. Thus quadrature
does not account for these mismatches. This is additional steady
coverage, not a corrected dynamic trajectory or a uniform spatial
error bound; see ``steady-two-direction-ribbons-20261117.json``.
Both total fields and their increments from the initial steady state
are reported, alongside the reference's own defect. Thus cancellation
of a common steady error cannot masquerade as complete validation.
The initial magnetic state is unchanged; the upper electric drive
jumps by its declared amplitude. A zero initial lower response has no
relative normalization floor: its absolute flux-rate defect remains
visible.

For the ribbon flux, use Stokes' theorem with the explicit gauge

.. math::

   \mathbf A_P=-\frac{r b_r}{\ell(\ell+1)}
       \widehat{\mathbf r}\times\nabla_\Omega Y_{\ell m},
   \qquad
   \mathbf A_T=-r b_{\mathrm{df}}Y_{\ell m}\widehat{\mathbf r}.

Solenoidality gives ``curl(A_P+A_T)=b``. The closed-perimeter integral
of ``A_dot`` equals the full ribbon flux rate, reducing the observation
cost without changing the magnetic field. Ideal along-field electric
integrals vanish, but the corresponding magnetic-vector-potential
integrals must remain. Tests differentiate this vector potential in
Cartesian space and independently integrate an analytic inductive
field on tilted-dipole ribbons, including both cap orientations. A
deliberately inconsistent trajectory produces nonzero defects, and a
magnetic observation from a different history is rejected.

The perimeter rule also has an independent IGRF Stokes control:
``coupled-igrf-stokes-graded-control-20261117.json`` compares it with
direct two-dimensional magnetic flux on the same saved degree-24
field. Current coefficients are smooth in ``sqrt(R-r)``. On cap
paths, setting the field-line fraction ``f=s**2`` resolves that
endpoint regularity without shifting a point, changing the field, or
modifying an interface. At order 24 the two cap discrepancies are
``1.54e-10`` and ``1.90e-10`` relatively; at order 48 they are below
``1.7e-15``. The closed ribbon reaches ``5.31e-14``. These are
magnetic-flux identity checks in webers, not dynamic Faraday results
or bounds on magnetic truncation error. A separate manufactured
square-root radial field tests the endpoint change in both caps.

Both surface and ribbon observations vary electric-path and
magnetic-flux quadrature independently. The same magnetic integral is
reused when only the electric rule changes, and vice versa. This
distinguishes integration errors from errors in the sampled physical
fields; it does not infer convergence from simultaneous cancellation.
Within each perimeter observation, fields at the two exact boundary
radii are reused, while interior evaluation stays in bounded batches.
``coupled-observer-boundary-reuse-control-20261117.json`` measures a
1.90--2.16-fold speedup on the three degree-24 IGRF ribbons, with
bitwise-identical evaluated arrays. This is a measured local speedup,
not an estimate of the full solve or higher-degree observation time.

These new observers do not change the active solve's frozen source
files. Their path/source quadrature and magnetic harmonic/radial
refinements remain distinct controls; agreement after refining only a
path rule cannot establish convergence of the magnetic representation.
The observer tests pass, and the four-, eight- and sixteen-direction
histories have supplied the physical results summarized above.
Their remaining temporal and spatial defects are not accepted.

Validation sequence
-------------------

This plan follows the completed steady cause-isolation investigation.
It is an active validation goal, not an acceptance report. The target
is the stated fixed-2020 IGRF, fixed-geometry, fixed-conductance,
linearized inertia-free gap model with its prescribed affine upper
load. A production MAGE workflow, evolving conductance and physical
accuracy on unresolved propagation timescales are separate claims.

1. Close the steady convergence check
-------------------------------------

The baseline is ``joined-angle-balanced-p56-cap48-20261116`` with
state SHA-256
``af12f70eebf3121719aa5867f26a852ad1a6c4a02d1ed47c7bf261752d15df97``.
The first targeted re-solve retains closed/cap meridional degrees
64/56 instead of 56/48, including the previously omitted dominant
voltage moments. All old and new currents, independent separating
sheets and both boundary potentials remain free. Longitude orders,
source and scalar spaces, geometry, conductances and upper load stay
fixed for this causal comparison. This is deliberately a targeted
control, not a claim to refine every approximation at once.

The normalized linear-work target is ``1e-10``, chosen before launch;
the baseline's achieved residual was ``1.855e-11``. Solver uncertainty
must be smaller than changes in the physical observations, regardless
of whether either nominal target is reached. The existing tighter-solve,
source-inverse, knot-split quadrature and independently retraced-path
controls supply separate measured uncertainties, not corrections to
the solution. Extend them where the new state exposes a limiting error.

The run automatically observes the same thirty ribbons, lower/upper
surface loops and integrated-current patches, whole-domain electric
potential compatibility, and matched finite-offset interface traces.
The moment-to-ribbon decomposition must show whether the old omitted
directions actually disappear after a coupled re-solve. A redistributed
error, a failed solve or improved matrix norm alone is not acceptance.
Use signed observations, global norms, normalized and absolute errors,
and fixed physical spatial scales across the compared resolutions.

The executable recipe, complete settings and immutable source snapshot
are ``targeted-current-refinement-recipe-20261116.json`` and
``targeted-current-refinement-sources-20261116.tar.gz``. All five
pipeline stages have completed. The 64/56 state improves all thirty
fixed ribbons and both whole-domain CF mismatch RMS values; lower
surface loops and retraced geometry retain smaller nonmonotone errors.
``targeted-current-refinement-comparison-20261116.json`` preserves the
complete signed comparison. The nested-space diagnostic correction is
described in :ref:`igrf-validation`. No completed result is overwritten.

2. Reconstruct the matching magnetic field and energy
------------------------------------------------------

Represent the same boundary potentials, volume FACs and separating
currents in the gap and lower current-free ball. Verify the boundary
traces, normal continuity, Ampere's law, solenoidality and interface
jumps independently. Keep current-field and potential-field terms
separate for diagnosis, but combine all of them in the actual field.

Assemble or apply the complete magnetic-energy form, including every
potential/current/sheet cross term and the lower ball. Reuse verified
geometric kernels and structured actions instead of constructing a
large dense matrix by default. Time and memory estimates must precede
any expensive assembly. Test independent mixed directions and the
relevant solution/rate directions; a whole-matrix norm or positivity
check alone can conceal a wrong small response. Separate harmonic-tail,
source, geometry and quadrature uncertainty. Old matrices with different
spaces or source kernels cannot become physical evolution operators.

The initial same-state volume controls are complete at harmonic degrees
12 and 24, using source orders 80/112 and independent radial samples.
They confirm current continuity on those resolved tests. They do not
yet supply a complete magnetic-energy form. Stable cap numerator
recurrences are now used directly by both volume-source and toroidal
energy integration. Unit tests cover current transport, grazing
residues and mixed volume/log/sheet pairings.

A dense double-precision Gram over the current and both scalar arrays
would be about 319 GiB before imposing coordinate constraints. Do not
build it. Contract diagnostic states before integration; retain a
structured or matrix-free full-state formulation for evolution. A
small contracted energy check alone does not define the dynamics.

``coupled_magnetic_check.py`` now observes the scalar traces by both
values and gradients, reconstructs the same potential-plus-current
field, and compares direct finite-band volume energy with Green's
identity including cross terms. Prescribed-field tests fix the signs,
normal/tangential traces and Ampere identity independently. This
observer's harmonic and radial cutoffs remain explicit controls; a
finite-band agreement must not be labelled full energy convergence.

The degree/radial-order 12/24, 12/48 and 24/48 observations have now
completed on the same 64/56 state. Their signed energy components,
boundary/current identities and fixed-radius comparisons are in
``matching-magnetic-comparison-20261116.json``. Radial refinement
changes the finite-band energy by ``1.9e-8`` relatively; extending
harmonics from 12 to 24 adds 1.68 percent without altering the common
field coefficients. The unobserved harmonic tail, complete energy
action and matching dynamic history remain required. The attempted
continuity-Hermite and leading-log interpolation changes did not
improve every probe and have not been automatically adopted.

The shared Hodge evaluator now contracts spline coefficients before
Fourier phases and reuses repeated latitudes, in bounded batches.
This changes only contraction order. The archived-versus-current
benchmark reports 49--153-fold improvement for the sampled batches,
with differences below ``1.6e-15`` relative; it is not a whole-run
speed claim. All 113 current/Hodge/boundary tests pass. The old source
is preserved in ``pre-factorized-hodge-sources-20261116.tar.gz``;
``factorized-hodge-equivalence-20261116.json`` records exact hashes.

The boundary potentials eliminated in the steady solver are magnetic
state coordinates. Do not equilibrate them at every time step or
otherwise impose steady surface Faraday during dynamics. The complete
dynamic state must retain their independent magnetic response, using
fixed background, geometry and loads for this benchmark.

An exact energy-coordinate simplification has now been checked on
the same saved degree-12 and degree-24 magnetic fields. Let the
potential field carry the **total** normal magnetic fields on both
spheres, and subtract its normal-trace lifting from the current
particular field. The latter is then solenoidal, zero-normal on both
spheres, and zero in the lower ball. Integration by parts gives

.. math::

   \int_{\mathrm{gap+ball}} \nabla\psi\cdot\mathbf b_J^0\,dV
   = \int_{\partial\mathrm{gap}}\psi\,\mathbf b_J^0\cdot\mathbf n\,dS
     -\int_{\mathrm{gap}}\psi\,\nabla\cdot\mathbf b_J^0\,dV = 0.

Thus the potential and zero-normal-current energies are orthogonal.
This does **not** discard the nonzero cross terms of the previous
free-current decomposition: its boundary-normal contribution moves
into the potential field. Neither total normal field is clamped, and
all FAC and sheet amplitudes remain. In the original spline/current
coordinates the transformed normals depend on both parts; their
energy action must include that dependence and its adjoint.

``matching-normal-coordinate-check-20261116.json`` records field and
load changes below ``9e-17`` relative, unchanged total energy, and
cross pairings below ``1.6e-17`` relative. Manufactured tests check
independent mixed fields, both traces and the earlier zero-normal
Green inverse. This is a verified coordinate identity, not a full
energy-tail or dynamic validation. A finite harmonic observer cannot
replace the complete scalar trial in the dynamics without a separate
space-convergence test; an under-ranked mass operator is not an
acceptable shortcut.

The optional DUCC adjoint now integrates the same weighted scalar and
vector source sums on the same arbitrary physical points. It does
not interpolate onto a different grid or solve a fit. Its real-Schmidt
normalization, phases, CF/DF signs, batches and source contributions
are checked against direct sums and manufactured fields. On the
complete degree-24 magnetic observer the acceleration is 2.30-fold;
energy changes by ``1.5e-15`` and the sampled field by ``4.5e-14``
relatively. See ``fast-magnetic-observer-equivalence-20261116.json``
and the immutable source archive it identifies. Higher harmonic
observers test the still-unresolved energy tail of the unchanged
steady state, not a new current-space solve.

The 48/96 observers identify the dominant tail as sheet--sheet
toroidal energy. Its known spherical Green integral is now evaluated
directly, with both directed mutual-sheet terms. Subtracting its own
finite-harmonic part gives the strictly above-cutoff sheet field's
energy, orthogonal to every retained field. That tail is added to the
total; no retained term is removed and no tail coefficient is fitted.
The degree-48-to-96 total-energy
change decreases from 0.446 percent to 0.00385 percent. Independent
radial and longitude controls of the direct sheet integral change it
by less than ``7e-10`` relatively. The complete spectra and comparisons
are in ``matching-energy-tail-comparison-20261116.json``. This is a
useful exact singular-sector integration, not a complete dynamic
energy action or a bound on every remaining harmonic tail.

The final degree-96 control increases source order 80 to 112, boundary
quadrature 8 to 12, longitude samples 288 to 384, source radial order
48 to 64, Green order 96 to 128, and energy radial order 64 to 96.
The total energy changes by ``1.7e-9`` relatively and the sampled
magnetic field by ``2.0e-8``. This coordinated numerical control is
well below the remaining harmonic increment. It holds geometry and
the solved state fixed; it is not current-space or dynamic convergence.
``matching-energy-balanced-comparison-20261116.json`` preserves the
complete signed comparison, including the nonmonotone small Ampere
defects (the maximum decreases to ``2.5e-7``).

Reusable energy actions and the full scalar traces
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The finite-band magnetic form is now a reusable ``LinearMap`` made
from small radial blocks, one per harmonic degree. Each block keeps
the lower jump, total upper scalar, radial current and tangential-DF
current factors. Solid-harmonic continuation, the free-current upper
trace subtraction, the lower ball and all cross terms are unchanged.
The degree-96/radial-64 form stores 12,979,200 bytes; its two-field
application takes about 0.04 seconds after 0.57 seconds of preparation.
It reproduces the independently saved complete energy, mixed Gram and
adjoint pairings within ``2.7e-15`` relatively. The action also passes
NumPy/JAX and JIT tests. CPU source integration now has a verified
unweighted synthesis adjoint on the same physical quadrature nodes.
See ``matching-magnetic-energy-action-portable-20261116.json``.

The current-to-harmonic map is now reusable too. The implementation in
``experiments/igrf/current_harmonics.py`` caches tube geometry and
separable profiles and supplies their exact transpose. It keeps every
volume, closed-logarithmic and independent sheet direction, including
the analytic grazing-kernel remainder. Shell geometry is prepared once;
there is no point-by-current unit-field array. On three actual IGRF
shells, repeated two-field actions are 32--35 times faster than the
previous streaming calculation and differ by less than ``2.3e-15``.

For all 64 radial shells at degree 96, preparation takes 80 seconds
and two-field forward/adjoint applications take 12/9.3 seconds. The
stored geometry and profiles occupy about 1.82 GB, versus 312 GB for
the dense source operator. The Chebyshev transform's transpose is
checked against independent cosine sums; it is not confused with
the inverse transform. The saved complete volume coefficients,
adjoint pairing and finite-band energy agree within ``8.1e-15``.
``matching-cached-current-shells-20261116`` and
``matching-cached-radial-currents-20261116`` retain the comparisons;
their matching ``-sources-`` archives preserve the executed source.
This supplies the source map needed by an energy action, not the
remaining full scalar form or an already validated dynamic trajectory.

The exact sheet-tail form is also prepared for all 226 independent
physical sheet coordinates, not just the saved state. Its finite
part is evaluated through the spherical harmonic addition theorem,
independently checked against explicit source moments. Three radial/
longitude rules (48/288, 64/384 and 96/512) take approximately 5, 9 and
29 seconds. The last relative operator-norm change is ``2.0e-7`` for
the tail and ``1.9e-9`` for the complete sheet form. The raw tail is
positive with eigenvalues approximately 0.000685--0.00246 in these
coordinates; no symmetrization, eigenvalue clipping or fitted shift
is applied. ``matching-sheet-tail-action-balanced-comparison-20261116``
records all three forms and the fixed-state comparisons. This handles
the toroidal sheet sector, not unretained volume/current cross terms.

**Do not invert the finite observer as the full spline-state mass.**
There are 127,352/57,276 independent lower/upper scalar coordinates,
but only 9,408 observed harmonics per scalar at degree 96. The scalar
energy map therefore has null spaces regardless of a small error on
one saved state. This is a limitation of using the observer as a
dynamic operator, not a defect in the existing steady solve, which
never uses that mass. Neither regularization nor steady elimination
is an acceptable way to hide the missing dynamic energy.

An exact full-trace alternative has now been checked independently.
On the unit sphere define the componentwise Coulomb single layer

.. math::

   (S f)(\mathbf n)=\int_{S^2}
      \frac{f(\mathbf m)}{4\pi|\mathbf n-\mathbf m|}\,d\Omega_m,
   \qquad \mathcal R\chi=\mathbf n\times\nabla_\Omega\chi.

With :math:`\langle\cdot,\cdot\rangle` denoting the unit-sphere
integral, the all-space magnetic energy of a potential jump at radius
:math:`a`, and the regular-ball energy of a scalar trace at radius
:math:`R`, are respectively

.. math::

   H_\infty(\chi)
      &= a\langle\mathcal R\chi,S\mathcal R\chi\rangle,\\
   H_{\mathrm{ball}}(U)
      &=R\left(2\langle\mathcal R U,S\mathcal R U\rangle
          -\tfrac12\langle U,U\rangle
          +\tfrac12\langle U,SU\rangle\right).

Indeed :math:`S Y_{\ell m}=Y_{\ell m}/(2\ell+1)`, and each Cartesian
component of :math:`\mathcal RY_{\ell m}` has the same degree.
The two symbols are :math:`a\ell(\ell+1)/(2\ell+1)` and
:math:`R\ell`, precisely the existing solid-harmonic energy forms.
Both retain the constant gauge correctly. Physical ``1/chord``
integration with a singularity-matched Gauss--Jacobi rule verifies
the identities, mixed fields and gauge independently of a harmonic
Green sum. The required self forms can thus retain the complete
joined scalar traces without introducing extra physical variables.

The full-state application of these weak boundary integrals is still
required. It must resolve the integrable coincident-source kernel and
interface regularity, use matching forward/adjoint maps, and be checked
against the saved harmonic/volume controls before dynamics. The finite
reflection, upper/lower and current cross terms remain explicit; this
identity does not authorize their omission. The verified identities
are a route to the complete form, **not an already implemented full
mass operator or permission to launch a partially constrained history**.

An isolated fast-integration control now evaluates these identities
with FMM3DBIE's locally corrected Laplace single layer. It is not a
PynaMIT dependency or part of the active coupled solver. The small
``potential_single_layer_gram`` helper exposes the two physical energy
forms, including complex mixed pairings, with NumPy/JAX support.
It does not repair nonsymmetric quadrature, erase the constant-mode
error, or make an indefinite approximation positive.

Known smooth spherical harmonics give relative energy errors below
``3.8e-8`` on the refined test mesh. The independent logarithmic-slope
trace converges as well: at 31,104 surface quadrature points the
default grading gives a worst relative self-energy error of ``4.12e-4``.
Stronger interface grading reduces this to about ``1.57e-5`` without
adding points or changing the trace. The signed mixed and gauge errors
are retained, not just the favorable self terms. These are manufactured
surface controls, not errors measured on the IGRF solution.

The prototype also exposes the exact discrete transpose by writing
the corrected single layer as ``S = K W_over P + C``. ``P`` is the
library's patch interpolation and ``C`` its local quadrature minus the
matching near point-source sum. On 31,104 points this cached expression
matches the native application within ``1.7e-15``; the work-adjoint
comparison is within ``7e-17``. Its interpolation/correction preparation
is reusable, but this does not make the raw Nystrom quadrature exactly
self-adjoint. Forward/adjoint consistency and physical symmetry are
different checks. No unexplained symmetrization is adopted.

``potential-single-layer-controls-20261116.json`` preserves the control
results, exact library commits, build settings and a source archive.
Before adoption, the same integration must cover the **actual** joined
IGRF scalar/current-tied traces, with nondegenerate surface patches,
controlled interface quadrature and matching work adjoints. The sphere
test mesh must not replace or silently interpolate the model's trial
space. Full energy tails, dynamic mass and same-history validation
remain required. The installed PynaMIT environment is unchanged.

An equivalent difference form now avoids subtracting large single-layer
terms. Let :math:`\Lambda Y_{\ell m}=\ell Y_{\ell m}` be the
regular-ball Dirichlet-to-Neumann map. Differentiating the ball Poisson
kernel gives, in the principal-value sense,

.. math::

   \Lambda f(\mathbf n)
     =\frac1{2\pi}\operatorname{PV}\int_{S^2}
       \frac{f(\mathbf n)-f(\mathbf m)}{|\mathbf n-\mathbf m|^3}
       \,d\Omega_m.

Its weak quadratic form is absolutely integrable for these continuous
piecewise-smooth traces. Since :math:`S1=1` and
:math:`\ell(\ell+1)/(2\ell+1)=\ell/2+(1-1/(2\ell+1))/4`,

.. math::

   H_{\mathrm{ball}}(f)
     &=\frac{R}{4\pi}\iint
        \frac{|f(\mathbf n)-f(\mathbf m)|^2}{d^3}
        \,d\Omega_n\,d\Omega_m,\\
   H_\infty(f)
     &=\frac{a}{8\pi}\iint
        |f(\mathbf n)-f(\mathbf m)|^2
        \left(\frac1{d^3}+\frac1{4d}\right)
        \,d\Omega_n\,d\Omega_m,
   \qquad d=|\mathbf n-\mathbf m|.

Using chord distance and tangent azimuth around each target gives
:math:`d\Omega_m=d\,dd\,d\beta`. Both integrands then use the finite
divided difference :math:`(f(\mathbf n)-f(\mathbf m))/d`, with positive
weights. Constants vanish exactly. This is an exact identity, not a
discrete graph approximation, an artificial diagonal correction or a
softened singularity. Its quadrature must still resolve the represented
trace and its interfaces.

``potential_surface_gram`` implements this weak form with NumPy/JAX.
Independent manufactured SH fields fix its normalization and mixed
pairings. ``scalar_energy_check.py`` additionally tests
:math:`|\cos\theta|` and
:math:`|\cos\theta|\log|\cos\theta|`, including their cross terms with
a smooth trace. The latter has a genuinely logarithmic slope at the
join. Exact interface splits and squared endpoint coordinates reduce
its relative energy error from about ``3e-5`` at order 16 to ``3e-7``
at order 32 and ``1.1e-9`` at order 64. Order 96 lies within the
independently bounded analytic-series tail. The entire four-field Gram
and unfavorable unsplit controls are retained in
``potential-difference-log-interface-compensated-energy-20261116.json``.
Compensated reference summation matters at this accuracy; earlier raw
accumulations remain diagnostic records, not the current reference.

The gap-energy assembly now accepts complete **both-boundary** scalar
self Grams, while retaining the reflected, lower/upper and every
current/potential pairing. Independent volume integrals test the full
matrix for mixed current coordinates. A reusable scalar-to-harmonic
map supplies the exact weighted adjoint for the remaining pairings;
it removes only the declared pole/gauge coordinates, not unresolved
physical directions. This prepares the necessary pieces, but the full
IGRF surface action, rank/accuracy controls and matched dynamics are
still open. Positivity of a self form is not full-model acceptance.

Actual IGRF surface energy and coefficient work
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The isolated single-layer controls now observe the same saved
``joined-angle-tail-p64-cap56-20261116`` state, including its actual
refined IGRF geometry and current-tied scalar traces. Rectangular
field-line charts collapse at a pole. Nondegenerate curved triangles
cover those small polar regions on the identical sphere; inverse chart
evaluation recovers the original scalar there. No pole displacement,
new field fit or change to a separating curve is introduced. Independent
checks of sphere area and the exact single-layer images of 1 and z
converge to a few ``1e-11`` or better.

The lower complete scalar self energy changes by ``3.12e-8`` relative
between the final two integration rules. It exceeds its degree-96
harmonic observation by about ``7.84e-5`` relative, a resolved positive
potential tail rather than a fitted correction. On the upper sphere,
the total potential and degree-96 particular-current scalar are kept
as two fields, including both mixed pairings. Refining both surface
directions reduces the mixed-pairing error against the independent
harmonic result from about ``6e-5`` to ``1.1e-8`` relative. No current
cross term is dropped to achieve that agreement. The finest contracted
integrals take about six to seven minutes each; a larger lower rule
stopped at the declared memory limit before allocation, and that
unfavourable resource control is preserved too.

``scalar_trace_operator`` evaluates the existing spline/Fourier scalar
and :math:`\mathbf n\times\nabla_\Omega f` on arbitrary physical
quadrature points, with sparse meridional operations and an exact
unweighted adjoint. It does not project into another field space.
``source_scalar_operator`` composes the existing source map with its
Poisson inverse, retaining current means and separating-line sources.
It applies equally to current amplitudes and rates; independently
evolving free potentials are not eliminated. The single-layer energy
action composes with these maps without a dense full-state Gram.

``magnetic_coordinate_operator`` now makes the complete state layout
explicit: FAC/sheet amplitudes, lower free scalar, upper free scalar.
It forms ``chi_total=psi_DF_lower+chi_free_lower`` and
``U_total=psi_DF_upper-chi_free_upper`` and retains the radial current
factors needed by the Green blocks. Its adjoint returns both tied
potential contributions to the current work. Independent block tests,
NumPy/JAX batches and JIT fix the upper sign and verify that pure free
potential perturbations remain magnetic states. The supplied source
maps retain their existing backend limitations. This composition
neither supplies missing harmonic tails nor turns the component checks
into a completed dynamic solve.

On the saved state, the new trace values/gradients agree with the
independent existing evaluation within ``1e-13`` relative. The energy
action reproduces the native quadrature within ``6e-15`` relative,
and coefficient pairings and raw adjoints agree within their numerical
integration tolerance. **These are component checks, not dynamic
acceptance.** Raw Nyström quadrature is not exactly self-adjoint;
individual coefficient-work discrepancies must be refined and reported,
not hidden by symmetrization. A stable scalar energy on one state does
not demonstrate resolution or rank on every trial direction. Current
tails, complete coupled mass/work actions, dynamic rates and the
same-history physical checks remain required. Reproduction sources,
signed results and qualifications are in
``igrf-surface-energy-controls-20261116.json``.

An important negative control now makes the rank limitation concrete.
With the 192-interval scalar trial, the 8-panel observation misses
53 independent directions even on one closed chart with zero endpoint
values and constant longitude mode. The 12-panel observation still
misses six; at 16 panels the sampled map is nearly singular. A
24-panel meridional rule removes that particular defect, without
changing the scalar trial. SVD is used only to diagnose these maps,
not to truncate or regularize the model.

The cheaper closed-sphere identities
:math:`\int L_i f\,d\Omega=0` and
:math:`\int(zL_i f+fL_i z)\,d\Omega=0` also locate angular aliasing
in the polar triangles. Their nominal polynomial order does not
resolve every Fourier test mode near the polar vertex. Resolving
longitude on those patches and aligning meridional quadrature with
the test knots removes the large defects without adding physical
coordinates. These identities must pass before promoting an energy
observer into a dynamic mass. The raw coefficient-work comparison
retains large changes under the insufficient rules; it is not hidden
by the much smaller change in a single state's scalar energy.

The targeted check resolves the full declared Fourier test bandwidth
on the polar patches (193 sectors) while using 64 sectors elsewhere.
With meridional panels aligned to the scalar knots, the maximum
constant-field integration-by-parts defect at 8 intervals falls from
0.231 to ``8.79e-9`` below and from 0.410 to ``1.55e-8`` above.
At 32 matched intervals these absolute defects are ``5.54e-10`` and
``9.75e-10``. The z-weighted identity behaves consistently. This
tests geometry, coordinate derivatives, joins and integration without
using the magnetic kernel. It identifies and remedies the sampling
defect; the corrected coupled energy action and history still require
their own checks. Increasing a single-state energy observer's nominal
polynomial order was not a sufficient acceptance criterion.

The next controls separate target integration from the magnetic kernel
using the saved state's degree-96 scalar field. Its exact harmonic
Dirichlet-to-Neumann image and its surface-curl weak form must give
the same work against every declared scalar test. Holding the test
space at **32 intervals**, a 16-panel integration gives relative
defects ``1.589e-3`` below and ``3.948e-4`` above. Matching the
integration to the test knots reduces these to ``1.982e-10`` and
``2.331e-9``. No singular kernel, source inverse or solve participates
in this comparison. It directly identifies underintegration of the
potential tests, not a failure of their physical energy identity.

The corrected single layer has also been applied to the actual complete
saved scalar. Fixing angular sampling changes lower 8-interval test
work by 3.02 percent and upper 16-interval test work by 2.53 percent,
while their total self energies barely change. With corrected angular
sampling, lower integration refinement from 8 to 16 panels changes
8-interval work by ``4.89e-5`` relative, but 16-interval work still
changes by ``1.53e-3``. This does not license a full 192-interval
dynamic mass: its fine test directions are still underintegrated.
The signed raw work, including its nonsymmetry, is retained.

Current-tied DF scalars are not independent magnetic coordinates.
Their energy work must be passed through the transpose of the actual
current-to-scalar source map. The same source inversion reproduces
the saved scalar exactly. In the upper physical current directions,
the old-to-refined work change is ``8.99e-8`` relative; correcting
angular sampling at 16 panels changes it by only ``5.03e-12``.
For lower current work, corrected 8-to-16-panel refinement changes
the result by ``4.52e-6`` relative and reduces the raw work-adjoint
discrepancy from ``1.58e-7`` to ``9.95e-9``. These are measurements
on this saved state, not bounds on every possible current direction.
The much larger unrestricted scalar-coefficient discrepancies must
therefore not be described as errors in every FAC equation. Independent
free potentials still require their own resolved quadrature.

``igrf-resolved-surface-work-controls-20261116.json`` records these
controls and their frozen sources. It also preserves a diagnostic
assertion stop at near-zero values and a driver wait timeout. The
former was independently checked on field scales before rerunning;
the latter is removed from the numerical command. Input reports are
checked before factorization, and completed current projections are
checkpointed individually. These driver failures are not accepted
energy results or evidence against the physical model. The kernel
cache now reuses native CSR ordering instead of allocating redundant
COO copies; real/complex actions and adjoints are checked against the
native integral without altering its quadrature. Full current tails,
coupled mass accuracy and a matching dynamic history remain open.

The full-state energy composition is now explicit in
``magnetic_energy_operator``. If ``Q`` evaluates the two total scalar
traces and the retained radial current moments, its action is

.. math::

   H=H_{\mathrm{lower,full}}+H_{\mathrm{upper,full}}
      +Q^*(R-D_{\mathrm{lower}}-D_{\mathrm{upper}})Q.

Only the already counted scalar self forms are subtracted from the
radial blocks. All retained current, reflection and mutual terms remain;
the particular-current upper trace must not be subtracted a second time
from the supplied complete upper self form. The implementation composes
existing linear maps and never forms a full-state dense Gram.

Independent volume integrals check mixed current/potential fields and
two scalar directions invisible to the finite observer. The latter
keep nonzero energy. An analytically known unretained reflection term
is checked separately, not mistaken for a missing self term or hidden
by tolerance. Portable batched/complex tests preserve raw nonsymmetric
quadrature and its true adjoint. The spectral, current and scalar-form
suite passes 207 tests, with NumPy/JAX checks inside the portable tests.
This verifies the composition, not the accuracy of a full IGRF mass:
its supplied surface/current actions must still pass the integration,
rank and dynamic-rate controls described above.

The local dynamic boundary-work map is now explicit as well:
``boundary_work_operator`` takes all current amplitudes and the free
scalar, reconstructs the physical boundary field, applies the load
tensor and returns work on both sets of tests. Its transpose keeps
Hall terms. Unlike the steady Schur solve, it never equilibrates the
free scalar. Independent field-column tests check the composed map,
its adjoint and batches. A subsequent complex-batch test exposed
real-only work accumulators in the shared source and line-trace maps;
their output dtype now follows the input. Real saved calculations are
unchanged. The combined current, boundary, scalar and energy suite
passes 296 tests after the complete toroidal composition checks
(two existing JUnit metadata warnings).

The matched 32-panel single-layer controls have also completed.
Relative to corrected 16-panel integration, work on the 32-interval
scalar tests changes by 0.162 percent below and 0.0397 percent above.
The raw reciprocity defects decrease to ``4.81e-6`` and ``1.67e-7``.
Work on finer 64/192-interval tests is still underintegrated; stable
scalar energy does not override that failure. Batched native calls
and four OpenMP threads give bit-identical saved forward/adjoint arrays
on the controlled comparison, with about threefold preparation/action
speedups. These are isolated native-integration tests, not a newly
installed dependency or a whole-model speed claim.

Current-direction energy, not just one-state energy
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``current_energy_resolution.py`` tests nine retained bounded FAC
directions on three physical shells, including the highest closed/cap
orders 64/56. It holds the actual current profiles and geometry fixed.
There is no boundary inverse, radial interpolation or time solve in
this check. Ampere's law directly gives
:math:`b_{\mathrm{DF},\ell m}=-rj_{r,\ell m}/[\ell(\ell+1)]`.
Every mixed toroidal shell-energy pairing is retained.

Doubling source order/longitude samples from 256/1024 to 512/2048
changes the common degree-384 coefficients by less than ``6.9e-13``
relatively. Nevertheless degree 96 misses up to 99.2 percent of the
degree-768 toroidal energy in these particular high-order directions.
Even degree 384 to 768 adds as much as 10.5 percent. The latter is
still a finite observation, not an infinite-band reference. These
percentages concern selected current tests, **not the error in the
saved steady solution or in the total magnetic energy**. They show
why a small tail on one state, complete scalar self forms and an exact
sheet-only tail do not yet provide a reliable full dynamic mass.

``igrf-composed-energy-and-mode-controls-20261116.json`` preserves
the surface controls, common-coefficient comparison, hashes and source
archive. The targeted steady solve uses no magnetic mass and is not
invalidated by this observer limitation.

A direct alternative is being checked in ``shell_current.py``. Reuse
the joined surface Poisson form with the unchanged physical volume
and line-current measures, rather than expand a localized current
into increasingly high global harmonics. With ``mu0=1``,

.. math::

   -\Delta_S\psi=j_r,\qquad
   \mathbf b_T=-\mathbf n\times\nabla_S\psi,\qquad
   \int_{S_r}|\mathbf b_T|^2\,dS=F^*L^{-1}F.

Here ``F`` is the conserved source load and ``L`` the scalar gradient
form. The quantity is the magnetic Gram per radial interval, without
the physical energy factor ``1/(2*mu0)``. Shared scalar traces and
explicit line loads impose the sheet derivative jump weakly; there
is no smoothing width, changed current space or new physical state.
The scalar trial remains a numerical approximation and must converge.
Analytic dipole volume/sheet/logarithm mixed-energy tests, a physical
field check and source-adjoint tests pass. The coarse 32/64-interval
IGRF trials miss high-order energy and are preserved as unfavorable
controls. On the most demanding tested shell, the largest relative
energy change falls from 45.8 percent (64 to 128 intervals) to
0.0514 percent (128 to 192) and 0.00481 percent (192 to 256).
The full mixed nine-direction Gram gives the same largest generalized
relative change, not just an agreement of isolated diagonal entries.
This is evidence on these nine directions, not a norm bound on the
entire 21,621-dimensional current space. The two other shells have
64/128 comparisons but not yet the same final refinement ladder.

At 192 intervals, reducing longitude order/samples and panel order
from 128/512/20 to 80/288/12 changes every tested energy combination
by less than ``5.9e-9`` relatively. Factor storage decreases from
3.35 to 1.32 GB; measured preparation decreases from 250 to 68 seconds
in these concurrent controls, not an isolated whole-run benchmark.
The final 256-interval compact control takes 94 seconds to prepare and
3.14 seconds for a nine-field energy action. Its physical field integral
agrees with source work to ``1.2e-13`` relative, with raw reciprocity
error below ``4.1e-15`` and maximum net source charge ``6.5e-14``.
The auxiliary Poisson space is not additional physical state.

``current-energy-poisson-comparison-20261116.json`` preserves all
favorable and unfavorable comparisons and immutable sources. This is
not yet an adopted full-gap form: radial integration, untested current
directions, the poloidal/current cross sector and matching dynamic
checks remain open. A small scalar energy tail on the steady state
must not be substituted for these remaining operator checks.

``magnetic_energy_operator`` can now accept an independently supplied
full-gap toroidal form in the same state coordinates. It replaces only
the already-counted ``jr/jr`` radial block. Toroidal and poloidal
magnetic fields are orthogonal on every sphere, so this keeps all
poloidal/current/potential pairings and avoids double-counting the
retained toroidal part. Independent volume tests include high-degree
toroidal currents invisible to the observer, mixed states and rates;
NumPy/JAX tests retain raw adjoints and complex batches. A shell-only
form or sheet-only energy is explicitly not a complete replacement.
This composition is tested; the full IGRF form to supply it is not yet
assembled and validated.

The next control expands from nine to eighteen supplied directions:
both closed logarithmic phases, cap grazing residues, independent
sheets and the unchanged steady state join the bounded FAC tests.
On the inner test sphere, 192 to 256 intervals changes the full mixed
Gram by at most ``3.62e-4`` relatively in this tested subspace; the
saved state's diagonal changes by ``1.53e-10``. Neither is a bound
on every current direction or a new trajectory. The logarithmic
source now reuses the lower boundary's analytic product weights.
For the interior-shell angle :math:`\theta` and original closed
label :math:`a_c`, the exact relation is

.. math::

   \log(\cos^2 a_c)
   =\log\!\left(\frac{R-r}{R-a}\right)+\log(\cos^2\theta).

There is no displacement of the singular endpoint. On the same
192-interval shell, this integration change alters the tested mixed
energy form by ``5.23e-5`` at most, and the saved state's energy by
``3.3e-12`` relatively. The analytic dipole mixed-energy error at
32 intervals decreases to ``1.31e-10``; the old fixed convergence
ratio was no longer meaningful near that reference-geometry floor,
so the test now includes genuinely coarser 2/4-interval controls and
has a tighter absolute target. Independent power/log radial Green
primitives test the poloidal field, regular lower-ball energy and
all mixed terms. The expanded suite passes 298 tests.

The full-gap controls explicitly separate three errors: angular
magnetic truncation, radial current interpolation, and Green/energy
quadrature. In particular the first 32-radius control's well-converged
Green integrals do **not** validate its high-degree source expansion.
At one identical physical radius, source order/longitude and observer
refinement leave common coefficients unchanged to ``7.8e-13`` in
norm. At independent radii, however, the 32-radius expansion has large
errors in degrees up to 192, including in the saved state; degrees
up to 48 are far better resolved. This is evidence of coupled radial
and angular sampling requirements, not a change to the physical FACs.
These are band-limited current-moment diagnostics, not percentages of
a Faraday defect or a full current-field norm: distributional sheet
currents do not have an ordinary volume squared-integral norm.
Acceptance instead uses magnetic energy and fixed finite-area
current, boundary and ribbon observables.
The 64-radius, degree-384 control retains common bands so those errors
can be compared separately. Direct toroidal Poisson integration uses
the actual currents on each sphere, not this radial interpolant.
Full-gap controls are checkpointed and have not yet been adopted as
a complete dynamic mass. All unfavorable controls remain preserved.

The completed whole-gap toroidal comparison now gives a largest
generalized 8-to-16-radius change of 4.89 percent in the eighteen-field
space, while the saved state's energy changes by only ``1.84e-9``
relatively. Meridional 192-to-256 refinement on the three original
spheres changes this mixed form by at most 0.0363, 0.0423 and 0.0821
percent. These are different uncertainty controls; one does not bound
the other. Every sphere includes volume, logarithmic and sheet terms
and their mutual energy. Raw field/source-work defects remain below
``1.3e-11`` in the whole-gap 16-radius control.

The completed 64-radius poloidal control identifies a more serious
under-resolution mechanism: radial aliasing can **overestimate**
magnetic energy, not merely omit a positive harmonic tail. An
independent manufactured factored source :math:`T_{47}(z)` aliases
exactly to :math:`-T_{17}(z)` on 32 Chebyshev roots. The computed
poloidal energy is then 7.72 times its resolved value; 64 and 96 roots
agree. Accurate Green quadrature of the aliased source does not
repair that difference. On the actual eighteen-current IGRF control,
32-to-64 radial refinement at degree 192 changes some combinations
by more than twice the finer current energy, even though its saved
state changes by only ``2.25e-6`` relative to toroidal plus poloidal
current energy. This is not a full potential/current energy ratio or
a Faraday error, and it does not alter the mass-independent steady
reference. The 128-radius common-band control has completed; the
32-radius direct toroidal integral has also completed.

Four completed independent spheres from that 128-radius preparation
already check the actual source between the older nodes. In degrees
through 192, the saved state's radial-current moment error drops
from 17.1--112.7 percent for the 32-radius interpolant to
0.0979--0.255 percent for 64 radii. This is a limited off-grid moment
comparison, not a magnetic-energy or whole-gap acceptance claim.
``current-energy-radial-offgrid-20261116.json`` retains the locations,
component-wise comparisons and hashes of those completed checkpoints.
The relevant regression suite passes 307 tests, with the same
two JUnit metadata warnings; Ruff and strict Sphinx checks pass.

The subsequent completed ``current_radial_check.py`` control uses
four newly integrated physical spheres at gap fractions
0.17, 0.51, 0.89 and 0.997, not the interpolant's own nodes. The
independent identity is

.. math::

   r\,\partial_r j_r+2j_r=\ell(\ell+1)j_{\mathrm{CF}}.

The right side comes directly from the transported volume and sheet
currents. The left side differentiates the saved radial-current
interpolant analytically. Multiplying by :math:`t=\sqrt{R-r}` keeps
the grazing factors explicit; it does not impose the identity.
Through degree 192, the saved-state relative continuity errors at
these fixed spheres change from at most 0.6395 percent for 64 radii
to ``8.93e-10`` for 128. All eighteen probes have continuity errors
below ``7.35e-6`` and factored current-moment errors below ``8.43e-5``
at 128 radii. Very low-band relative errors of nearly absent high-order
probes are not useful whole-current norms; absolute errors and
reference norms are retained alongside each relative value.

``current_energy_quadrature.py`` then holds that same 128-radius
expansion fixed and increases Green and energy orders from 128 to
192 and 256. The 128-to-256 poloidal Gram change is ``2.84e-13`` in
relative Frobenius norm, or below ``7.4e-12`` on the mixed eighteen-
field current metric. In contrast, 64-to-128 radial interpolation
changes some combinations by 57.2 percent on that metric, while the
saved-state current energy changes by only ``1.45e-10`` relatively.
This independently isolates radial-source aliasing from quadrature
of the interpolant. The metric includes the sixteen-shell toroidal
form plus finite-band free-current poloidal energy, not the full
potential/current mass. The complete comparison, raw Gram asymmetry,
input hashes and reproducible calculation are preserved in
``current-radial-refinement-comparison-20261116.json``.

An independent analytic dipole control has also been extended from
low-degree examples to closed-current degrees 32 and 64. Its field
is obtained directly from :math:`F'(\psi)=\alpha(\psi)`, without the
surface Poisson solver, saved current interpolants or harmonic magnetic
projection. Angular 192/256/384 controls agree to about ``4e-13``
relatively; the adaptive radial reference requests relative accuracy,
not an absolute tolerance larger than the small high-degree energy.
The fixed radial rule is nonmonotone before resolution: for degree
64 its 32/64/96-node errors are -0.00912/-0.0750/-0.0342 percent;
128 nodes agrees with the adaptive reference. Degree 32 is resolved
by 64 nodes. This explains why one apparently favorable coarse
toroidal integral cannot establish radial convergence. It does not
transfer that accuracy bound automatically to IGRF. See
``closed-polynomial-high-order-radial-refined-20261116.json``.

The completed toroidal 16-to-32-radius comparison is not yet converged:
its largest generalized change is 6.90 percent on the eighteen-field
space, while the saved-state change is only ``2.59e-9`` relatively.
The most sensitive combination is dominated by closed degrees 32/64
and the axisymmetric logarithmic coordinate. All 8/16/32 controls have
identical source-code hashes, current spaces, geometry and shell rules;
the difference is not a mixture of old and repaired implementations.
``current-toroidal-radial-comparison-20261116.json`` preserves the full
signed forms, conditioning and most sensitive combination.

The logarithmic coordinate is not a plain low-frequency logarithm.
``CurrentBasis`` removes its first 65 Legendre moments:

.. math::

   \alpha_{\log}(x)=\frac{65}{\sqrt{2}}\left[
      \log\frac{1-x}{2}+1+
      \sum_{\ell=1}^{64}\frac{2\ell+1}{\ell(\ell+1)}P_\ell(x)
   \right].

This is an invertible conditioning of the existing polynomial-plus-log
space, not smoothing or a new physical current. Its fine remaining
structure explains the stricter integration requirement. The analytic
dipole field with this same remainder gives a 16-to-32-radius energy
change of 1.72 percent, compared with 1.73 percent for its IGRF diagonal.
Its 64/96-radius errors are -0.115/-0.0219 percent; 128 radii agrees
with adaptive integration. The benchmark uses an analytic logarithmic
primitive and a squared-distance angular substitution at the interface.
That substitution removes the earlier reference's own angular error,
without shifting any physical endpoint. Angular 192/256/384 controls
then agree within ``4e-13`` relatively. A separate shell test compares
this analytic field with the actual orthogonalized current source.
See ``closed-logarithmic-remainder-radial-graded-20261116.json``; the
ungraded reference is retained as a diagnostic, not the final oracle.

``current-energy-gap-comparison-20261116.json`` preserves these
comparisons, source archives and unfavorable results. A separate
Fourier product-to-sum optimization reproduced the same discrete
quadrature, but only marginally improved its small kernel and did not
establish a useful whole-preparation speedup. Its source and results
are archived; the active form keeps the simpler direct products.

A separate interval-wise assembly now groups spline quadrature before
scattering each local stiffness block. It retains the original scalar
trial, geometry, tensor, integration nodes and weights. In the isolated
actual IGRF control, preparation decreases from 70.0 to 34.1 seconds;
the eighteen-field Gram changes by ``1.13e-13`` relatively. Both the
Poisson and Hall/load contracts pass 39 tests. Explicit batched matrix
products are important: an initial three-operand ``einsum`` variant
passed the same tests but was much slower and was stopped. Its sources
and partial inputs are preserved rather than presented as a success.
After the unchanged 32-radius calculation completed, the verified
interval assembly was installed in the active code. The 64-radius
control has completed with its immutable isolated copy. The active shell
action also stops solving identically zero DF right-hand sides; a
regression test verifies the solve-column count. These are observed
stage timings, not a whole-model speed claim. See
``interval-assembly-comparison-20261116.json`` and its source archives.

The completed 32-to-64-radius comparison still changes the eighteen-
direction mixed form by -10.34 to +9.30 percent. The independent
analytic dipole mixture of degrees 32/64 and the conditioned logarithm
gives -10.21 to +9.18 percent under the same radial refinement. Its
128/192-node forms agree with adaptive integration within ``6e-13``.
Thus this particular nonmonotone cross-term error has an independently
reproduced quadrature mechanism. It is not established IGRF convergence:
the subsequent 128-shell control tests that prediction below. The
saved IGRF state's
32-to-64-shell energy change remains only ``6.52e-10`` relatively.
``current-toroidal-r64-comparison-20261116.json`` preserves the raw
mixed matrices, conditioning, source changes and analytic comparison.

The poloidal angular tail remains a separate gate. At the corrected
128-radius source representation, increasing harmonic degree 96 to
192 adds as much as 7.39 percent on the tested current-energy metric,
dominated by closed degree/order 64/64. The saved-state increment is
``9.53e-6``. The normalizing toroidal metric here uses 64 shells and
is itself not fully converged; these are observed increments, not
certified error bounds. A finer angular control must refine radial
source representation with it. See
``current-poloidal-angular-increment-20261116.json``. Finishing the
toroidal integral alone will not finish the current or total mass.

An FFT action now evaluates the unchanged surface Poisson quadrature.
A longitude-averaged separable form is used only as a preconditioner;
the true action retains every metric coefficient. On three IGRF
spheres, all eighteen current probes recover the direct solution
within ``1e-9`` in the field energy norm; mixed-form changes remain
below ``4.4e-10``. The recomputed residuals, including roundoff above
the requested iterative tolerance, are recorded. The preconditioner
stores 4.1 MB versus the 1.32 GB full band factor, plus 85 MB of metric
data. Iterative solves are slower per right-hand side; this is a
storage improvement, not a claimed whole-run speedup. Repeated cap
profiles are grouped exactly by their Fourier envelope power, with
shared arrays instead of repeated phase/hemisphere copies. The source
and energy checks preserve both angle and historical sine coordinates.
The relevant suite passes 320 tests, including explicit FFT/transpose,
complex-batch and source-work checks. These numerical changes do not
alter the state space, loads or current profiles.

Full-trace self energy from surface Poisson resolvents
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

An isolated alternative to the large singular-kernel cache now uses
the exact unit-sphere identities, with :math:`A=-\Delta_\Omega`,

.. math::

   H_\infty(f) &= a\langle f,A(1+4A)^{-1/2}f\rangle,\\
   H_{\mathrm{ball}}(f)
     &=2R\langle f,A(\sqrt{1+4A}+1)^{-1}f\rangle.

These have the existing symbols :math:`a\ell(\ell+1)/(2\ell+1)`
and :math:`R\ell`; the curvature term is not an artificial shift.
Both can be evaluated using positive integrals of shifted surface
Poisson solves. If :math:`K,M` are the stiffness and unit-sphere mass
forms, their common integrand is

.. math::

   K[(1+s^2)M+4K]^{-1}M,

with weights :math:`2a\,ds/\pi` and
:math:`4Rs^2\,ds/[\pi(1+s^2)]`, respectively. This avoids subtracting
large square-root terms and introduces no exterior physics or new
dynamic variables. Resolvent quadrature for fractional elliptic
operators is an established numerical strategy; see
`Bonito and Pasciak <https://arxiv.org/abs/1307.0888>`_. Its general
theory is not a proof of this complete IGRF model.

Two qualifications matter. A fractional power of a discrete Galerkin
Laplacian is not the exact projection of its continuum fractional
power; auxiliary-space convergence must be checked. Also, the
auxiliary Laplacian must retain the constant mode. A point Dirichlet
condition imposed merely to fix the magnetic gauge would change its
spectrum. The control removes the known constant by a mean-zero
coordinate transformation, not spectral clipping or regularization.

There is also a useful variational sign check. For a fixed physical
trace ``f`` in nested auxiliary spaces, the shifted inverse pairing

.. math::

   q_V(f)=\max_{u\in V}
   \{2\langle f,u\rangle-\|u\|^2-\beta\|\nabla_\Omega u\|^2\}

increases as ``V`` grows. Thus
``<f,A(I+beta*A)^(-1)f> = (||f||^2-q_V(f))/beta`` decreases.
Both self forms are positive integrals of this expression. With
exact quadrature/solves, nested auxiliary refinement therefore gives
decreasing upper approximations to the same physical energy, rather
than a fitted regularization. The stable implementation uses the
original stiffness action, not this subtractive proof formula.
Independent quadrature and solver errors must still be controlled;
the argument is not an accuracy bound for the current field or the
complete dynamic model. Each scalar self form also satisfies
``S <= radius*K``, which bounds a trace perturbation by its gradient.

``fractional_surface_check.py`` checks continuous cusp and logarithmic-
slope traces against independent analytic Legendre sums. The maximum
unit-diagonal mixed-energy error decreases from about ``1.7e-3`` at
four intervals to ``3.9e-7`` at 64. Separate source-integration and
resolvent controls are retained; the 256-node resolvent result agrees
with the dense generalized-eigenvalue oracle within ``7.1e-10``.
The constant has zero energy and the smooth degree-two field has its
independently known normalization. The analytic-series tail bound is
retained, not assumed zero. See
``fractional-surface-energy-control-20261116.json``. This is an
axisymmetric manufactured control, **not an adopted IGRF mass**.
Only the two scalar self forms would be replaced; all reflection,
current and mutual terms remain in the complete energy composition.

Actual IGRF actions now use ``surface_resolvent.py`` and
``fractional_igrf_check.py``. They retain the full nonaxisymmetric
metric, use solid-angle rather than physical-area mass, and keep the
constant in the shifted solves. Exact knot insertion refines the
auxiliary space from 192 to 384 intervals without changing any saved
trace, current or boundary law. ``fractional_surface_comparison.py``
uses the transpose of that insertion to compare identical tests.

.. list-table:: Same-trace auxiliary-space refinement, relative change
   :header-rows: 1

   * - Boundary
     - Scalar self energy
     - Work on 32-interval tests
     - Work on all 192-interval tests
   * - Lower
     - ``9.82e-12``
     - ``1.67e-7``
     - ``9.66e-6``
   * - Upper
     - ``8.30e-13``
     - ``3.36e-8``
     - ``2.27e-6``

The independently corrected 32-panel singular-kernel integration
agrees on 32-interval work to ``5.04e-6`` below and ``1.38e-6`` above.
On the full fine-test vectors it instead differs by factors 14.4 and
3.64 in relative coefficient norm. Those old vectors were severely
underintegrated despite accurate scalar energies; they are preserved
as failed controls, not averaged into the new reference. These norms
diagnose coefficient work and are not physical error bounds.

Doubling lower physical quadrature from 12 to 24 points per knot
interval changes the full fine-test work by ``5.24e-10``. Separately,
128 versus 256 resolvent nodes change upper energy/work by
``1.11e-6``/``3.86e-6``. The 256-node rule is retained; the independent
analytic control above bounds its error more tightly. Explicit
positive-symbol bounds on the omitted logarithmic integration tails
are saved with each action.

Requested CG tolerance is not reported as achieved accuracy. The
recomputed coefficient residual reaches ``6.31e-9`` in the first
lower action despite a request of ``1e-11``. An independent constant-
difference evaluation halves that residual but changes the physical
gradient by only ``2.36e-12`` relatively. It therefore does not explain
the earlier work discrepancy and has not been adopted as another
code path. The complete raw residual histories remain in the reports.
The new tests also cover physical degree-one/two solid harmonics,
exact scalar refinement, the gauge, full-metric actions and zero data.

The lower 192/384 actions take about 176/385 seconds; upper actions
take 75/154 seconds in these concurrent controls. Their metric/area
storage scales with quadrature points, not a large singular-neighbor
matrix. These timings are not a whole-simulation performance claim.
Evidence is in ``fractional-igrf-*-20261116`` and
``fractional-constant-mode-control-20261116.json``. They still observe
one saved total trace and manufactured fields; they do not certify
every possible dynamic rate or complete the current cross terms.

Degree-shared current Green kernels
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The poloidal reconstruction now makes its source role explicit:
only tangential DF current generates ``br`` and ``bcf``. The toroidal
field remains ``bdf=-r*jr/[l(l+1)]``. ``poloidal_green_array`` computes
the radial map once per degree, and ``poloidal_field_coefficients``
applies it to all harmonic orders and field columns. The energy form
reuses the degree-only radial metric instead of repeatedly evaluating
the same kernels for every order and quadrature sphere. Lower-ball,
both Green branches and all mixed current-coordinate terms remain.

Six smooth/sheet/independent-segment, free/zero-normal comparisons
agree with the preserved implementation. The controlled mixed-energy
and boundary-trace differences are ``3.26e-16`` and ``3.85e-16``.
One degree-64, 32-radial-coefficient, six-field benchmark decreases
from 0.276 to 0.028 seconds; it is a small concurrent benchmark, not
an end-to-end speed claim. Analytic radial Green tests remain separate
from this equivalence check. See
``poloidal-green-reuse-control-20261116.json``.

``poloidal_current_refinement.py`` uses the same physical source
operator but checkpoints only the DF component required by this
energy. Raw samples and their cosine expansion are both retained in
disk-backed arrays, transformed in independent angular blocks.
This removes unused components, not currents, and makes the coordinated
256-radius/degree-384 control feasible without large duplicate arrays
in memory. All eighteen directions and cross terms remain. The small
end-to-end comparison against the full-component driver agrees to
``7.18e-15`` in coefficients and ``4.12e-15`` in energy. The full
joint refinement and its independent off-node observation are now
complete, as reported below; neither alone validates a coupled mass.

The completed 128-shell toroidal control
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The 128-shell IGRF control is complete. Its 64-to-128 change, measured
over all eighteen mixed current directions, is -3.9154 to +4.2471
percent. The worst combinations remain in the closed-32, closed-64,
and conditioned log-64 sector. The independently derived dipole form
predicts -3.8709 to +4.2139 percent. The close agreement reproduces
both signs and the magnitude of the previously nonmonotone change;
it identifies radial integration of the oscillatory mixed fields,
not a new boundary condition or altered current law.

The saved steady state's diagonal changes by only ``1.06e-10``
relatively. Checking that field alone would again miss the problem.
The maximum independently integrated field/source-work discrepancy,
scaled by individual field energies, is ``3.73e-11``. The largest
recomputed coefficient residual is ``1.74e-7`` despite a requested
CG tolerance of ``1e-10``; this is reported, not represented as an
achieved tolerance. The physical energy checks are distinct from
that poorly scaled coefficient norm.

These are differences from the 64-shell form, not a claim that the
128-shell form has a 4.25-percent error. The analytic mixture resolves
at 128/192 shells, but cannot certify the IGRF result. A same-source
96-shell control has now completed against the 128-shell form.
Its mixed change is -0.000301 to +0.042044 percent; the independent
analytic prediction is -0.000264 to +0.037816 percent. The worst
mixture is still closed-32/closed-64/log-64. The unchanged steady
state's energy changes only ``5.58e-16`` relatively. This verifies
the predicted reduction rather than interpreting single-state
agreement as a uniform operator bound. The 96-shell field/source-work
defect is below ``4.19e-11`` in the stated diagonal scaling; its
maximum recomputed coefficient residual is ``1.19e-7``, not the
requested ``1e-10``. These two accuracy measures remain distinct.
Poloidal, potential and current/potential cross-form checks remain
separate requirements.

``toroidal_radial_comparison.py`` preserves the raw mixed forms,
signed generalized changes and analytic reference in
``current-toroidal-r96-r128-comparison-20261116.json``. Its companion
figure illustrates why single-state energy agreement is insufficient;
it is labelled as component validation, not a dynamic trajectory.
``poloidal_radial_check.py`` supplies the separate off-node DF-source
check for the coordinated poloidal refinement. Its small end-to-end
control is ``poloidal-df-offnode-smoke-20261116``; that deliberately
coarse interpolation is a diagnostic-pipeline test, not an accuracy
claim for the full calculation.

The completed joint poloidal refinement
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``poloidal-df-r256-L384-20261116`` retains the same eighteen current
directions, samples 256 radii, and observes degrees 96/192/384.
``poloidal-df-r256-offnode-20261116`` independently recomputes the
sources at gap fractions 0.17/0.51/0.89/0.997 using source order 512
and 1280 longitudes instead of 384/1024. The largest DF-moment error
over all fields and bands is ``1.18e-6``; within degree 384 it is
``1.12e-6``. The saved-state errors are below ``3.19e-10``. These
are finite-band source checks, not pointwise sheet norms or a new
radial/CF continuity test.

``poloidal-joint-refinement-comparison-20261116`` separates three
changes in the same finest toroidal-plus-poloidal energy metric:

* Increasing Green/energy order 256 to 384 changes the mixed forms
  by less than ``1.9e-13``.
* At common degree 192, increasing source radii 128 to 256 and
  longitude samples 640 to 1024 changes free-current energy by at
  most ``1.46e-6``. The zero-normal and zero-total-scalar associated
  current fields change by at most ``9.21e-12`` and ``5.22e-6``.
  The last difference includes the upper potential image and its
  cross energy; it is not hidden in a free-current-only comparison.
* Angular increments 96-to-192 and 192-to-384 have maximum mixed
  changes 7.253 and 1.828 percent. Both remain dominated by the
  closed degree/order 64/64 direction with the log order-64 direction.
  The corresponding zero-normal changes are 7.254 and 1.791 percent.
  The saved current state's changes are much smaller: ``9.53e-6``
  and ``4.79e-6`` in the free-current metric.

The nearly fourfold decrease locates the dominant remaining measured
error in the angular representation of this same current mixture.
It is not proof of the asymptotic rate or a bound on the unobserved
tail. Increasing only source or energy-integration order is no longer
the appropriate remedy. The field, its boundary liftings and energy
must continue to use one consistent band when assessing rates and
the eventual dynamic trajectory. No extrapolated tail, eigenvalue
repair or changed physical load is used in these comparisons.

Composing potential work with the physical state
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The auxiliary scalar space is not a new physical state. The map in
``scalar_refinement_operator`` performs exact spline knot insertion and
Fourier zero-padding; its transpose returns work to the unchanged
physical coefficients. Shared chart joins are counted once, and the
auxiliary constant is retained. The physical source map still gives
``chi=psi_DF(alpha)+chi_free`` below and ``U=psi_DF(alpha)-chi_free``
above. Both free potentials remain independent during dynamics.

``potential_self_operator`` supplies the resolvent action and its
computed transpose. Composing these with the source and refinement
maps retains current--potential cross work. Manufactured physical
fields test the resulting complete form against independent volume
integration, including the upper sign and both free-potential blocks.
The twenty focused tests in
``igrf-fractional-composed-tests-20261116.xml`` pass, including scalar
values, gradients, integer/real/complex batches and adjoint pairings.
No matrix symmetrization or static elimination is used.

``fractional_current_work.py`` applies this composition to the actual
saved IGRF energy observations, without repeating their resolvent
integration. It separately reports source reconstruction, total-trace
reconstruction, current/free-potential duality and the refinement of
both work vectors. These remain one-trace controls, not operator-norm
bounds or a completed dynamic trajectory. An initial coefficientwise
comparison failed at near-zero entries (maximum absolute difference
``4.71e-14``); its record is preserved. The coefficient and physical
gradient norms change by ``2.69e-9`` and ``5.27e-10`` respectively.
The diagnostic reports both and gates reconstruction on the physical
gradient at ``1e-9``. Exact refinement is checked separately using the
unchanged saved coefficients, and ``S <= radius*K`` supplies a bound
on the recomputed trace's self-energy error. A coefficient norm is not
silently relabelled as magnetic-field accuracy.

Both actual boundary compositions are complete. Auxiliary refinement
changes the entire current-work vector by ``1.23e-13`` below and
``1.03e-11`` above, while the free-scalar work changes by ``9.66e-6``
and ``2.27e-6``. The source adjoint and the sum of current/free-scalar
pairings reproduce total-trace work within ``3.1e-15`` relatively.
The lower reconstruction difference changes the energy pairing by
``1.25e-10`` and has a self-energy norm bound of ``1.13e-9``; the
upper bound is ``2.00e-12``. Batched and single-RHS solves agree
exactly in this control, so the lower difference is not caused by
batch splitting. The source/assembly revisions and their hashes remain
explicit. Reports are ``fractional-current-work-lower-20261116`` and
``fractional-current-work-upper-20261116``. These are still one-field
checks, not an arbitrary-rate bound.

The broader suite after this composition passes 575 tests in
``igrf-shared-energy-composed-tests-20261116.xml``. Two further
``igrf-poloidal-component-tests-20261116.xml`` tests independently
verify the free, zero-normal and zero-total-boundary-scalar current
energies by volume integration. ``poloidal_refinement_comparison.py``
uses those forms to distinguish source/angular refinement from energy
quadrature while retaining the current's potential liftings and all
cross terms. Neither changing energy coordinates nor inspecting these
associated current fields changes the physical boundary conditions.

Prepared current actions and the shell-coordinate correction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``BoundaryCurrent`` now owns one prepared physical source-load map and
its adjoint, including the two net-source rows. ``poisson_inverse``
retains the quadrature metric and separable preconditioner, not the
complete preparation geometry. ``shell_toroidal_form`` composes these
as :math:`F^*L^{-1}F` and solves only the nonzero radial-current right
hand sides. No current family is removed; the DF source is identically
zero for this toroidal-only component. Finite-tolerance CG linearity,
reciprocity and physical field/work agreement are explicitly checked.
The recursive CG stopping residual is not a physical-error certificate.

On all 21,621 current coordinates, three actual shells retain about
136.7 MB each, instead of 349.8 MB. Old/new full work vectors agree
within ``2.7e-13`` relatively, including an independent random full-current
direction. The geometry derivative now expands its Fourier tensor in
bounded batches; the same three sampled outputs are bit-for-bit unchanged.
An independent unsorted/repeated-coordinate test checks this contraction
against the direct tensor expression. These are memory/contraction
changes, not source interpolation or magnetic truncation.

``toroidal_gap_form`` prepares positive radial quadrature and reuses
the shell actions. An eight-shell, full-current composition control
retains 1.02 GiB and repeats a four-field action in 29 seconds. Its
physical field/work and reciprocity differences are below ``3e-14``.
**Eight shells are not adopted as adequate radial resolution.** The
128-shell cache would still be substantial; the entire energy action,
including the free potentials and poloidal contribution, remains a
separate performance and accuracy gate.

The same sixteen-interval analytic whole-gap test initially failed.
This isolated an auxiliary-coordinate defect, not a new boundary
condition. For the reference dipole,

.. math::

   \sin\theta=\sqrt{r/R}\cos a,\qquad
   q=1-\frac{\theta}{\theta_s},\qquad
   \theta_s=\arcsin\sqrt{r/R}.

The old ``1-cos(a)`` trial represents a field smooth in ``a`` near
``r=R`` as a function with a square-root layer. The new ``q`` is linear
in reference colatitude; the physical tangents, metric, current measures
and interface traces still come from the same IGRF field lines. Stable
sine-product/angle identities evaluate the inverse and its derivative
without subtracting nearly equal squares or shifting an endpoint.

``toroidal-cap-coordinate-analytic-20261116.json`` compares both source
snapshots against exact dipole volume/sheet mixed energies. At sixteen
intervals and sixteen radial nodes, relative whole-gap error drops
from ``3.5227e-6`` to ``1.2874e-10``. All mixed terms are retained.
Its accompanying figure is an analytic component diagnostic, not a
visualization of a validated dynamic trajectory. The initial failed
test report is preserved, as are both source archives; the acceptance
threshold was not relaxed to obtain this improvement.

The corresponding IGRF controls use the identical eighteen current
directions, including the saved state, at three fixed physical radii.
The near-upper sphere's area error decreases from ``2.0101e-5`` to
``2.22e-14`` at 192 intervals. Refinements at 128/192/256 intervals
are recorded in ``toroidal-coordinate-comparison-20261116.json``.
At that extreme shell, some closed-current fields become almost
proportional. Normalizing differences by its nearly singular local
Gram spuriously amplifies roundoff; instead the comparison retains
all directions in the fixed completed whole-gap current norm. The
shell-density difference is multiplied by gap width for dimensions:
it is **not** a whole-gap error estimate. No rank cutoff or matrix
symmetrization is used.

The independent 192-interval source control increases Gauss order
12 to 20 and longitude count 288 to 384. Its mixed-density changes
are below ``1.7e-10`` in that norm on all three shells. This rules
out source quadrature as the explanation of their remaining cap-current
trial differences. The new complete radial integral must still be
controlled: the older 96/128 results do not automatically bound the
new auxiliary space. ``cap_current_energy_check.py`` independently
integrates dipole current fields to investigate those angular errors,
without using the Poisson matrix as its reference.

The saved lower and upper boundary source/energy actions have also
been recomputed after the compact-map change. The previously measured
source-gradient differences remain ``5.27e-10``/``8.29e-12``; mixed
source/energy pairings agree within ``2.7e-15``. These are checks of
the unchanged steady state's traces, not a new history. The latest
focused regression run passes 740 tests. The full matched dynamic
trajectory and its independent Faraday checks remain uncompleted.

The remaining cap error has now been independently reproduced and
resolved as a trial/source coordinate mismatch. This is distinct from
the preceding near-upper coordinate defect. Cap current polynomials
resolve their endpoint layer in field-line angle ``a``. Below the upper
sphere, the admissible scalar coordinate behaves as ``q`` proportional
to ``a**2`` near the separator. Knots clustered quadratically in ``q``
therefore resolve ``a`` much less efficiently than the source basis.
The scalar is still a spline in the regular colatitude ``q``; only
its knots are mapped from the existing angle-clustered rule. Closed
charts retain their previous knots. All charts share exactly one scalar
interface value; no normal-derivative condition or extra unknown is added.

The independent Fourier reference makes the mechanism particularly
transparent. With :math:`t=\log\tan(\theta/2)` and nonzero longitude
order :math:`m`, the sphere Poisson equation becomes

.. math::

   (-\partial_t^2+m^2)\psi
       =r^2j_r\sin^2\theta,\qquad
   G_m(t,t')=\frac{e^{-m|t-t'|}}{2m}.

``cap_current_energy_check.py`` integrates this pole-regular Green
function against the physical dipole cap and separating sources,
splitting integration at its derivative jump. It does not use the
surface Poisson matrix as its reference. At cap degree/order 56/56
and 128 scalar intervals, the largest tested mixed-energy error falls
from ``6.97e-3`` to ``8.94e-8`` near the lower sphere and from
``1.12e-3`` to ``1.14e-7`` at the middle sphere. At 192 intervals the
errors are below ``4e-9``, comparable with the independent reference's
``5.8e-9`` quadrature change. Do not claim finer reference accuracy
from those numbers. The separate axisymmetric current primitive and
exact delta-source sheet energy fix the normalization and signs.

The actual IGRF control retains all eighteen current directions and
all their mixed terms. Its 128-to-192 then 192-to-256 differences,
in the previously defined fixed gap norm for shell densities, are:

.. list-table:: Corrected shell trial refinement
   :header-rows: 1

   * - Physical sphere
     - 128 to 192
     - 192 to 256
     - Leading final mixture
   * - Near upper
     - ``6.30e-7``
     - ``6.10e-8``
     - Grazing cap and separating sheet, order 56
   * - Middle
     - ``1.20e-7``
     - ``8.01e-9``
     - Closed degree/order 64 and logarithm
   * - Near lower
     - ``2.38e-3``
     - ``1.15e-6``
     - Closed degree/order 64 and logarithm

Thus the formerly stalled cap error is not merely hidden in a scalar
norm. The critical mixed directions are preserved and identified in
``toroidal-cap-knot-final-refinement-20261116.json``. The remaining
near-lower change is a different, sharply decreasing closed/logarithmic
component. These are fixed-shell controls, **not a new trajectory or
an integrated energy bound**. Matching 96- and 128-shell integrations
at 256 intervals have now been started, with each shell checkpointed.

Fine cap knots also expose ordinary assembled-factor roundoff: in the
analytic constant-current test at 64 intervals, physical field/work
agreement is about ``1.3e-9`` with direct Cholesky and ``1.2e-14`` with
the matrix-free quadrature action. ``shell_toroidal_form`` now uses the
prepared CG inverse with an explicit tolerance, without automatic solver
selection or fallback. The independent field/work acceptance threshold
is unchanged. Direct factors remain available for explicit modest-size
comparisons and the separately validated boundary problems.

``SurfaceForm`` owns the chart-specific knots and a single sparse
meridional evaluation/joining operation, reused by physical quadrature
and independent scalar observations. This removes their duplicated
joining code. Tests check different knots, unsorted observation points,
complex adjoints and exact shared interface values. An initial attempt
to move the closed-chart knots too was rejected; its source snapshot
and failed tests are preserved, rather than changing the closed-space
acceptance thresholds. The current source archive is
``aligned-cap-energy-sources-20261116.tar.gz``; the shared regression
passes all 741 tests after the final changes. Strict Sphinx validation
also passes. Pytest's six warnings concern ``record_property`` with
JUnit xunit2 output, not failed numerical assertions.

The final 256-interval source control independently increases longitude
samples from 288 to 384 and Gauss order from 12 to 20. Its largest
shell-density change is ``3.0e-11`` in the same fixed gap norm; the
report is ``toroidal-cap-knot-quadrature-comparison-20261116.json``.
The remaining trial differences are not explained by this quadrature.
The full 21,621-current operator check at 256 intervals also includes
random combinations outside the eighteen diagnostic directions.
Field/work agreement is within ``2.2e-13``, reciprocity within
``1.5e-13``, and additivity within ``1.3e-14``. Each shell retains
180.6 MB; this still requires a memory budget before caching the entire
gap. These sampled controls are not a uniform bound on the operator.
See ``toroidal-aligned-cap-full-operator-20261116.json``.

The final boundary-source rechecks, after the shared sparse evaluation
change, preserve the saved physical gradients within ``3.58e-10``
below and ``1.69e-11`` above. Complete current/free-scalar work pairings
agree within ``9.7e-16``. These reports are
``fractional-chart-basis-work-lower-20261116.json`` and its upper
counterpart; they do not replace the auxiliary-resolution controls.

Exact scalar refinement now consumes the actual per-chart spline bases,
not knots reconstructed from interval counts. This prevents a refined
energy action from silently representing a different physical trace.
Non-nested spaces fail explicitly; nested knots are inserted without a
fit, and shared interface coefficients are counted once. The lower and
upper 192-to-192 and 192-to-384 maps are bit-for-bit unchanged, as recorded
in ``actual-knot-refinement-equivalence-20261116.json``. All 31 focused
refinement/resolvent tests pass, including different chart knots, physical
values and gradients, complex adjoints and nonuniform nested refinement.
The running radial controls do not import this refinement code and are
unaffected by that repair.

The complete focused suite after the actual-knot refinement repair
passes all 750 tests in 439 seconds; its report is
``igrf-final-chart-regression-20261116.xml``. Ruff and strict Sphinx
checks pass as well. The six JUnit metadata warnings described above
remain separate from numerical test results.

The matching full-current harmonic source has also been measured before
caching it through the gap. ``current_operator_check.py`` compares all
eighteen preserved physical current directions with the completed DF
samples, while retaining all 21,621 current coordinates. A random full
current and independent harmonic work check the complete adjoint. At
degree 192, source order 384 and 640 longitudes, sample differences on
three fixed spheres are below ``9.1e-13``; adjoint differences are below
``2.6e-15``. The per-shell forward/adjoint actions on nineteen fields
each take about four seconds. This is source-map verification, not
completion of its radial/energy composition.

Sharing identical cap profiles reduces this same operator's retained
arrays from 127.8 to 78.8 MB per sphere, without changing current
coordinates, source nodes or quadrature. The cap recurrence already
supports selected phases; both hemisphere legs reuse its distinct
meridional profiles. The toroidal shell code previously used this
same separation. The source snapshot before this change is
``pre-current-profile-sharing-sources-20261116.tar.gz``; the completed
physical comparison is ``current-shared-operator-L192-q384-all-20261116``.
The 87 current-basis/source tests pass for both angle and sine cap
coordinates, direct/fast transforms, batched actions and adjoints.
All 185 spectral-energy tests also pass after this change. The initial
profile-sharing test report retains a missing argument in the new test
setup; correcting that setup required no numerical implementation or
acceptance-threshold change.

A separate cheaper source-quadrature trial was **not adopted**.
Order 256 misses the predeclared ``1e-9`` source comparison tolerance
on the near-lower shell, with differences up to ``1.4e-8``. Holding
meridional order 384 while reducing longitudes from 1024 to 640 agrees
within ``9.1e-13``; restoring 1024 longitudes at order 256 leaves the
larger discrepancy. This isolates the meridional sampling, but does
not by itself distinguish its quadrature and roundoff contributions.
Both unfavorable reports are retained. No threshold was relaxed and
no integrated-energy accuracy is inferred from these shell norms.

Coupled energy assembly and dynamic contract
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``coupled_energy.py`` now assembles the complete mass on the independent
state ``(FAC/sheets, lower free scalar, upper free scalar)``. Source
Poisson inverses, full scalar self forms and SH continuation use their
own explicitly supplied forms. Exact insertion in their actual knots
preserves the physical traces. The upper trace is
``psi_DF_upper-chi_free_upper``; the particular current-field trace is
subtracted inside the radial Green block exactly once. Full toroidal
energy replaces only the retained radial-current/toroidal block.
No free potential is statically eliminated, and all physical cross
terms remain. The assembled maps do not materialize a full-state matrix.

The small dipole composition test uses independently prepared volume
FACs, sheets and paired logarithms. Direct gap/lower-ball field integrals
check the mixed energy; a dense generalized eigenproblem independently
checks the scalar self contribution. The complete small mass has minimum
diagonally scaled eigenvalue ``4.9411e-4`` and condition number about
11,959, with no eigenvalue clipping or regularization. Physical boundary
data drive a 20-percent step from a steady initial state. At 0, 5 and
20 seconds the energy rate agrees with directly integrated boundary
power to ``5.15e-14`` relative. Both the currents and free scalars evolve.
This verifies composition, rank in that small space and dynamic signs;
it is **not** an IGRF convergence result or independent reconstruction
of the full gap electric field. The report is
``coupled-energy-dynamic-contract-20261117.xml``. The related scalar,
refinement and assembly suite passes 73 tests.

The harmonic projection now rejects a longitude rule below its basic
Nyquist requirement. Distorted physical charts still need independent
quadrature refinement; the check is not an accuracy certificate.
``harmonic_trace_check.py`` observes the unchanged IGRF traces with
different integration rules and compares scalar moments with physical
gradient moments using integration by parts. The load/source grids
are not silently reused for a higher-degree magnetic observer.
The completed degree-192 control retains the same saved state and
native scalar knots. Scalar/gradient pairings agree within ``8.3e-13``
in the specified scalar self-energy norm; order 12/480 versus order
20/768 changes the projected traces by at most ``1.01e-12`` below and
``5.8e-13`` above. Thus this projection quadrature is not a significant
error source for the saved traces. It does not certify arbitrary rates
or the unretained harmonic tail. The report is
``harmonic-trace-quadrature-L192-20261117.json``.

After these additions, the full focused regression passes **755 tests**
in 463 seconds, including the small coupled dynamic contract and
NumPy/JAX tests for the portable operators. The report is
``coupled-energy-full-regression-20261117.xml``. The two corrected
whole-gap toroidal controls remain independent running calculations;
they do not import the changed assembly/projection code.

Free-scalar resolution versus auxiliary energy resolution
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Separately, test whether the free scalar trial is unnecessarily fine.
The current/source representation and free potential trial serve
different approximation roles and need not share the same interval
count. ``scalar_resolution_check.py`` first fits nested scalar spaces
and observes physical fields on the unchanged paths. A 32-interval
coefficient fit has errors below ``1e-9`` but changes lower loop
voltages by up to 102 microvolts. Coefficient agreement alone is
therefore not an acceptance test or a replacement equilibrium.

``matching-free-scalar-solve-recipe-20261116`` performs complete
coupled 32- and 64-interval controls with unchanged source inverses,
current basis, geometry and loads. The completed 32-interval solve
retains all 21,621 currents and both free potentials. Its largest
ribbon/lower-loop/upper-loop errors are 0.944/38.1/3.72 microvolts;
the corresponding normalized maxima are ``3.65e-8``, ``1.89e-7``
and ``2.67e-8``. The 64-interval control also completed: maximum
ribbon/lower-loop/upper-loop errors are 0.784/22.7/0.788 microvolts.
Its worst normalized lower loop is ``2.71e-7``, larger than the
32-interval worst normalized loop: these are different physical probes,
not uniform pointwise improvement. All three current solves reach
about ``1e-10`` relative work. Their free-scalar counts are 35,188,
65,076 and 184,628. Common-point electric-field RMS changes relative
to the fine baseline are at most ``1.44e-5`` and ``4.54e-6``.
``matching-free-scalar-solve-comparison-20261116.json`` preserves
signed observations, current balance, quadrature uncertainty and
physical field comparisons without interpolating saved field samples.

The larger surface-loop errors relative to the fine baseline remain
visible, even though their physical normalizations are small. Matching
energy/rate tests are still required before adopting a smaller dynamic
space. Do not replace the baseline just because a smaller state is
easier to evolve, or use a good steady fit as a bound on arbitrary rates.

The separate ``small-free-scalar-solve-recipe-20261116`` continues the
same controlled comparison at 8 and 16 intervals. It retains the same
21,621 currents, sheets, source inverses, Fourier orders and physical
loads, with complete re-solves and independent path checks. These
smaller trials have not been adopted. The 8-interval solve exhausted
its three restart cycles: 364 current actions reached ``5.27e-9``
relative work, above the requested ``1e-10``. Its completed independent
checks give maximum ribbon/lower-loop/upper-loop errors of
3.73/57.8/45.7 **millivolts**, much larger than the 32/64 controls.
The corresponding normalized maxima are ``1.07e-4``, ``2.35e-4`` and
``3.09e-4``. This is an unfavorable control, not an accepted equilibrium
or a clean separation of spatial and remaining solver error. The
16-interval stage also completed its three cycles and all
independent path checks. It reaches ``1.37e-10`` work, narrowly missing
the requested tolerance; maximum ribbon/lower-loop/upper-loop defects
are 29.0/572/340 microvolts. These remain worse than the 32/64 controls,
so neither the 8- nor 16-interval state replaces the verified baseline.

A separate coordinate diagnostic tests the total lower potential jump
and upper scalar instead of the free scalar. These are
``chi_total=psi_DF+chi_free`` and ``U_total=psi_DF-chi_free``.
For the 32-interval coefficient fit, fitting the total lower jump
changes loop voltages by 1.30 millivolts, versus 0.102 millivolts
when fitting only the free scalar. This is not a coupled re-solve or
a proof that total-potential coordinates cannot work. It does show
that absorbing the known current-tied trace into a coarse free trial
is not automatically a simplification: the explicitly represented
transmission terms carry useful spatial structure. They remain in
the current implementation; no boundary law has been changed.
See ``matching-total-potential-resolution-20261116.json``.

3. Check one corrected time-dependent history
---------------------------------------------

Initialize the complete state from the verified steady solution and
evolve with matching work and energy operators. The first executable
control is a declared 20-percent drive step; it must distinguish the
permitted electric jump from continuous magnetic state and currents.
Keep input, output and internal integration times distinct and repeat
temporal refinement independently of spatial and magnetic-observer
controls. Smooth-drive validation remains separate; a step test of the
reduced equations does not establish accuracy on unresolved physical
propagation timescales.

On that identical, hash-identified history, independently evaluate:

* both physical boundary laws and surface Faraday;
* full ribbon induction, including the potential, volume-current and
  separating-current magnetic-flux rates;
* volume/sheet current continuity and interface transmission;
* complete magnetic energy, its rate, boundary drive and losses.

Use the ODE magnetic rate, not finite time differences or a rate fitted
to the electric field. Numerical equality of quantities manufactured
from the same matrix is not an independent physical check. Boundary,
current, volume, ribbon and energy observations must converge together
within reported uncertainty at specified resolved scales. If an
equation or interface inconsistency persists, identify it explicitly
rather than adding smoothing, a resistance floor or fitted correction.

4. Visualize the validated observables
--------------------------------------

After the preceding calculations and checks, produce scientific figures
from their saved arrays. Show lower/upper electric fields and currents,
FAC patterns and separating surfaces, magnetic response versus time,
signed spatial residuals, fixed-observable convergence, and the complete
energy budget. Distinguish geographic coordinates from field-line labels,
state units and component conventions, and retain uncertainty and
unfavourable probes rather than plotting only successful comparisons.
Label unvalidated quantities as such if a preceding gate fails.

Preservation and completion
----------------------------

Preserve source, indexed Git history, checkpoints and validation
evidence. Disk cleanup may remove only explicitly verified unused,
regenerable artifacts under the user's authorization. The completed
cause-isolation goal does not satisfy this new full-validation goal.
Completion requires the matched numerical checks and visual evidence,
or a demonstrated formulation inconsistency with a reproducible
counterexample; neither a diagnosis nor a running calculation suffices.
