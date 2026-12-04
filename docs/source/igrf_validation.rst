.. _igrf-validation:

IGRF induction validation
=========================

.. note::

   Archived record, kept unchanged below this note. The current model is
   :doc:`inductive_gap_model`, with the adopted upper boundary in
   :doc:`upper_boundary`, and current status in :doc:`inductive_gap_status`.
   Results here use the previous upper-boundary law.

Status, 2026-12-03: **experimental; full physical acceptance is incomplete.**
This is a fixed-2020, degree-13 IGRF benchmark, not a MAGE trajectory or a
production ``Simulation`` feature. The provider uses IGRF-14's 2020
coefficients; degree 13 is the spherical-harmonic truncation, not the
IGRF release number. The formulation, its numerical approximation and
its physical accuracy are separate claims.

**Current decision: the lower Faraday switch is not yet validated.**
Changing the imposed upper electric gradient leaves the lower electric
field and both normal magnetic rates unchanged in the increment.
Follow one closed IGRF line from north to south, cross to a neighbouring
line on the ionosphere, return along that line and close the loop on
the ionosphere. The electric increment does no work along either
ideal field line or either lower-boundary segment. Faraday therefore
requires **zero incremental flux rate through the whole ribbon**,
including both poloidal and toroidal magnetic fields. Averaging
such loops over a finite footprint preserves that zero. This checks
a rate at a switch, not a time history, a point value at a sheet or
an equation involving displacement current.

**What is now pinned down:** restoring every broad, order-zero/one
12-cell FAC pattern changes the 32-circuit error from 8.75 to 8.69 mV
RMS. Even the best possible amplitudes in that release cannot bring it
below 3.13 mV while preserving the parent equations. Smooth FAC tests
on the same field independently reproduce the nonzero voltage; this
is not simply an inaccurate loop measurement. See the :ref:`complete
broad-current comparison <igrf-complete-broad-release>`. Test the
current space in both apex height and longitude before trusting a
time history. Even with longitude orders through eight free, the
:ref:`magnetic-energy bound <igrf-passive-sector-bound>` excludes an
RMS below about 4.10 mV on the sixteen original and staggered rings
on this field mesh. This is a bound, not the new solve's measured
voltage. A discrepancy in a discrete magnetic solve does not by itself
refute the continuum mapping law.

The :ref:`separate drive-selected switch study <igrf-narrow-footprint-work>`
compares four freely re-solved current spaces under the same drive.
On sixteen held-out 250 km circuits the parent gives **9.17 mV RMS**,
adding three short-wavelength longitude FACs gives **8.45 mV**, adding
three finer apex-height FACs instead gives **183.55 mV**, and including
both gives **181.83 mV**. Their mutual work is included. On a separate
100 km geographic circuit the corresponding signed voltages are
**−45.27, +35.08, −162.51 and −81.33 mV**. Neither the height
enrichment nor a sign change establishes convergence. These are
failures of the tested discrete solutions, not proof against the
continuum model.

**What the crossed re-solves tell us.** At the same fixed drive, eight
reserved 250 km circuits have RMS voltages of **44.03 mV** at 87 current
patterns, **8.98 mV** after adding three induced responses in the original
current basis, and **98.22 mV** after instead adding three finer FACs.
Zero is the target. These are free re-solves with the same boundary law,
not different ways of observing the same currents.
Subtracting the broad part of the finer FACs is **not** a remedy:
on the independent 100 and 500 km circuits the new solve misses zero
by **+693 and +1,021 mV**. Freeing the broad and fine parts independently
still leaves **+393 and +1,079 mV**, even though both sets of work equations
now hold. The new fine currents take roughly the same induced forcing
but have much smaller magnetic work per unit amplitude. Their large
response is a property of this discrete solve; it is not evidence that
the boundary law is wrong or that the resulting currents are physical.
See the :ref:`individual work and held-out circuits <igrf-free-companion-result>`.
Freeing four neighbouring currents independently reduces the 250 km
current-work error from −81.28 to −17.23 mV, but leaves the 100 km
circuit at about −181 mV. This identifies a local representation error,
not a cure for the remote one (:ref:`local current re-solves
<igrf-free-neighbouring-currents>`).
Refining the magnetic work *among the six new current patterns* and
letting all rates readjust moves the independent voltages by at most
4.15 mV; the joint 500 km defect remains above 1 V. This isolates
that block. An independent whole-field reconstruction also tests the
poloidal mutual work with the other currents and sheets. On the
balanced rate, raising geographic degree 96 to 160 changes the
fine-current forcing by only **0.52%**. Through the native response
this shifts the 250 km voltage by **+2.20 mV**, against a **+461 mV**
error. The toroidal coupling and readjustment of the original currents
are separate checks.

**Spatial coverage: the 84-to-87 refinement improves every reserved site.**
On eight 250 km ribbons chosen by geometry alone, the fixed-drive RMS
falls from **169.30 to 44.03 mV**. Every site improves. The worst
remains at 270° traced apex longitude: **−362.99 to −104.05 mV**
instead of zero. Raising the observation's poloidal degree from 96
to 128 leaves the same comparison at **169.26 to 43.80 mV**.
The reduction is also present for every mixture of
the three imposed drives in the eight-site RMS. Direct volume-current
work and an independent poloidal flux integral agree within 0.023 mV
on the fixed drive. With current rates fixed, increasing the toroidal
field mesh from 96 to 128 intervals changes the worst ribbon by only
**0.00007 mV**, and any reserved voltage by less than **0.0008 mV**
over the unit-drive span. This checks field reconstruction, not an
equilibrium computed on the finer mesh.
At 270° even the smooth projected FAC test gives −113.43 mV, so
unresolved detail in the observation does not explain the −104.05 mV.
Across 7,405 smooth tests, the coarse work norm falls from 0.251 to
0.062, but the independent fine part rises from 0.162 to 0.166 V
per unit FAC density. That does not make the worst ribbon a fine-scale
error: its −104.05 mV consists of **−122.81 mV coarse, +9.38 mV fine,
and +9.38 mV physical minus projected footprint**. Both the coarse
current response and the independent fine equations still matter.
See the :ref:`held-out longitude survey <igrf-held-out-longitude-ring>`.

**Adding finer FACs alone is not the remedy.** Starting from those
same 87 patterns, release three more charge-balanced FACs chosen from
the work on the fine current family, without fitting a ribbon. Holding
the *space* of original currents fixed but re-solving every amplitude,
the independent 100 km voltage worsens from **−60.64 to −180.88 mV**;
the 250 km control worsens from **−31.46 to −79.84 mV**. At 500 km
the fixed-drive magnitude decreases, but the worst drive worsens.
At the **same size of 90**, adding three responses in the original
current space instead reduces the 100 km error to **−42.37 mV**
and the 250 km control to **−8.16 mV**. The raw fine FACs contain a
large broad current: on this drive 92.57% of their squared source
density lies in the coarse family. This is a density measure, not
magnetic energy. On the actual 100 km circuit, the **−155.59 mV**
direct contribution from the new FACs separates into **−208.80 mV**
from their broad part and **+53.21 mV** from the fine remainder.
The broad part also dominates at 250 and 500 km. The :ref:`crossed comparison and source attribution
<igrf-finer-fac-source-result>` distinguish the two responses. Neither
90-pattern solution passes the switch test. On the raw-FAC branch the
individual current equations confirm why a small solver residual is
misleading: the broad and fine tests give **+1.073 and −1.073** times
the squared magnetic correction on the fixed drive. Only their sum
was made zero. No new continuum law is required to test them separately.
This identifies a defect the raw-FAC solve could hide. Removing that
cancellation did not remove the circuit error.

Keep all twelve FAC pairs free, both boundary laws fixed, and add three
current responses chosen from the work equations alone. At 84 → 87
patterns the independently observed fixed-drive voltages are **−124.62
→ −60.64 mV** at 100 km, **−139.49 → −31.46 mV** at 250 km, and
**−12.69 → +8.66 mV** at 500 km. The worst voltage over the three
normalized physical drives also decreases at every footprint. The
improvement at 100 km survives all five tested poloidal solve degrees
from 32 to 96. Its remaining voltage is not an initial electric-field
jump or an error measured metres from a sheet.

On the new rates the 250 km current's own work gives **−32.622 mV**,
versus **−32.611 mV** on its traced ribbon. The three most recently
added FAC loads account for **−24.47 mV** of that work, down from
−130.08 mV. Across all 87 trial fields the native ribbon and work
differ by 4.10 ppm of the work functional's magnetic dual norm.
This is evidence of missing current equilibration, not a proof of
steady or dynamic validity. See the :ref:`crossed re-solves and
independent controls <igrf-87-current-response>`.

**Where did the 250 km discrepancy enter?** On the 84-pattern
solution, the undriven current's own work equation gives **−138.899 mV**.
Integrating the flux rate around its circuit gives **−138.889 mV** in
field-line coordinates and **−139.486 mV** in geographic coordinates.
All three should be zero. The geographic poloidal and toroidal
contributions are −0.813 V and +0.674 V: the mismatch is 17.2% of
the larger contribution, not a roundoff error. It is already in the solved
current rates when tested outside the reduced trial space. It is not
created by the geographic reconstruction. This identifies a failure of
the finite solve, not a contradiction in the continuous boundary laws.
This is not a coincidence of the fixed drive. Across the entire
three-drive span at unit physical drive norm, the largest 250 km
work residual is **205.63 mV**. The field-line circuit and the
work equation differ by at most **0.011 mV**; the geographic
degree-208 circuit and the work equation differ by at most **10.25 mV**.
On this control, **−130.075 mV** is the unresolved response to the
newest three FAC loads; the original currents' response to the imposed
drive by itself leaves only **+0.003 mV**. Reconstructing the same
currents with 128 rather than 96 toroidal field intervals over the
whole gap changes that 250 km equation by just **−0.00021 mV**.
This field refinement does not remove the discrepancy.

**Two independent tests now separate the failures.** On these same
rates the peak closed-patch Ampère error falls from **5.72% to 1.59%,
0.219% and 0.196%** as the meridional field is refined on three
audit spheres. Raising longitude field resolution instead barely
changes that peak. Independently, free the four bounded currents
neighbouring the 250 km circuit and re-solve all current amplitudes.
The still-held-out central voltage improves from **−139.49 to
−51.34 mV**; the 100 km voltage hardly moves (**−124.62 to
−124.28 mV**). Freeing the central current too enforces its own
work but does not repair the other circuits. This is evidence for
a local missing current response and a separate shell-field error,
not a validated switch or a failure of Faraday's law.

On the 84-pattern state the 100 km physical voltage can now be
reconstructed one change at a time. Its smooth closed-current
test already gives **−82.47 mV** instead of zero. Restoring the
physical apex shape gives **+0.52 mV**; restoring omitted
traced-longitude modes gives **−43.04 mV** (−30.26 poloidal,
−12.77 toroidal). The resulting **−124.99 mV** agrees with the
separate native perimeter to 0.002 mV, and the geographic result
is **−124.62 mV**. Finer observation explains the difference
between the two tests; it cannot repair the work imbalance in
the original current rates.

**Earlier free re-solves: the choice of currents matters more than their count.**
Starting from the same 75-pattern state, add either three patterns
for the currents induced by the existing loads, or three independent
patterns built from charge-balanced closed field-aligned current (FAC)
pairs. Keep the boundary laws and
the magnetic solve resolution unchanged; re-solve all amplitudes.
At a common geographic observation degree of 208, the held-out 100 km
voltage moves from **−123.71 to −63.72 mV** with the induced currents,
but to **−449.04 mV** with the extra FACs. At 500 km the corresponding
values are **−6.30, −2.85 and −105.27 mV**. Raising only the toroidal
observation degree to 384 gives **−93.83, −33.95 and −418.75 mV**.
The extra FACs therefore worsen the 100 km result by about 325 mV
at *both* cutoffs. Letting all twelve FACs vary while retaining the
three response patterns selected for nine gives **−350.86 mV** on the
finer 100 km observer. Selecting the three responses *after* the
FAC release instead gives **+123.99 mV** there and **−49.60 mV**
at 500 km. Holding the FAC amplitudes fixed would give +4.49 mV
on the finer 100 km loop, but that is not a free solution. The
+119.50 mV difference is almost entirely the change in the FACs'
effective magnetic work, not in their effective driving voltage.
Retaining **both** sets of responses (84 free patterns) gives
**−124.62 mV** at 100 km and **−12.69 mV** at 500 km. The respective
worst normalized drives still give **157.31 and 382.53 mV**.
The change of sign, from negative to positive and back, persists at
every tested poloidal solve degree (32, 48, 64, 80 and 96).
None of these current spaces passes.
At 128 meridional intervals the closed-patch Ampère discrepancy is
4.17% just after FAC release and 5.72% with both response sets.
Better current circulation or a small voltage in one reduced space
is not a Faraday pass.
See :ref:`the two matched refinements <igrf-paired-current-refinements>`.

**How far does the current-space explanation reach?** Twenty re-solves
vary the current space and the poloidal field degree independently.
The 100 km error changes sign as the current space changes, even at
fixed field degree. Increasing the degree alone does not remove it.
On the 75-pattern rates, a 250 km undriven original current gives
**−10.417 mV in its work equation** and **−10.409 mV on its native
magnetic circuit**; both should be zero.
Projecting the physical 100 km footprint onto the original smooth
current family gives **−358.34 and −88.51 mV** at 63 and 75 patterns,
versus **−359.74 and −93.83 mV** independently around the full circuit.
The current equations expose the discrepancy without an approximate
inverse or sampling within metres of the separating sheet. On the
84-pattern solution, **97.2%** of the remaining squared work on the
original smooth closed-current family lies at traced-longitude orders
0–32. At 100 km its projection accounts for −92.59 mV of the measured
−124.62 mV; it does not explain the entire discrepancy.

**Why refine both sets of currents?**
Across 7,405 smooth FAC tests, the 75-pattern solution reduces the
fixed-drive work norm to 0.637 of the 63-pattern value. About 92%
of the remaining squared norm now belongs to current shapes absent
from the original smooth family. The narrow circuit and this broader
check therefore point to complementary refinements: finish the induced
current response and release finer FACs with their magnetic response.
The three new charge-balanced FACs were selected without using any
circuit. Together with the earlier nine they span 60.6% of the fine
work error (squared norm) on the 75-pattern rates, versus 0.0253% for
the nine alone. Releasing them changes the rates: this fraction does
not predict the sign or size of a held-out voltage. Before accepting a
joint refinement, test the wider current family and the circuits again
on its own rates.

The earlier 48-pattern value of **+4.45 mV** at 100 km is not a better
converged solution. Releasing three FACs without enriching their
induced currents moved it to **−966.79 mV**. The 5,845 original
current equations, tested on the same fields, account for −973.46 mV
of the observed −971.24 mV change with a frozen inverse used only for
diagnosis. The :ref:`free-source comparison <igrf-nine-fac-switch>`
also tests the wider current space and an independent magnetic field
resolution. This identifies a representation error; it neither
requires a new term in Faraday's law nor proves the full formulation.

**How the earlier results fit.** On the 96-interval magnetic field, releasing
three more closed FAC patterns moves a held-out 500 km loop from
**+2.1 to +511.1 mV** on the same drive. A 250 km loop that corresponds
to an original current gives **−92.3 mV**, and testing that current's
own undriven equation gives **−91.8 mV**. Its missing response to the
three added FACs accounts for **−92.0 mV**. Integrating nine more
original-current responses and re-solving all 39 amplitudes brings the
500 km voltage down to **+257.0 mV** and the 100 km voltage from
**−168.1 to −96.8 mV**. It does not restore zero, and the 250 km
control worsens to **−110.2 mV**. The held-out errors are sensitive
to the currents' mutual magnetic work; holding the FAC amplitudes
fixed gives misleadingly small errors. On the free 39-pattern rates
the control's own current equation gives **−108.815 mV**; the
response to the three additional FACs accounts for **−106.573 mV**.
The independently reassembled work changes the fixed-drive geographic
voltages by less than **0.013 mV**. This locates a remaining
current-space error, not a failure of the continuous boundary law.
Selecting a second block from current equations alone and re-solving
48 amplitudes reduces the fixed-drive errors to **+4.45 mV** at
100 km, **+42.84 mV** at 500 km, and **−18.01 mV** on the 250 km
control. The 100 km result is sensitive to the observation cutoff;
the worst drive still gives **62.18 mV** on that footprint. An
independent smooth ideal continuation rules out incompatibility of
this particular imposed upper gradient at grazing. A separate test of
3,864 closed-current equations shows why this is not yet acceptance:
on the fixed drive their work residual norm drops by 19.5%, but one
drive combination worsens by 2.8%. Most of the remaining work is
on resolved longitude orders, not just near the separating sheet.
These are switch-rate results; they do not validate a steady or
time-dependent trajectory. The
:ref:`controlled comparison <igrf-common-field-switch>` describes how
to distinguish original-current readjustment, field resolution and
observation error without fitting a circuit.

**What the earlier field established.** Separately resolving how the
original currents respond to the upper
drive and to the finer FACs reduces the independent 100 km error from
**408.49 to 97.16 to 32.16 to 19.33 mV** on the same preselected drive
(original rates: **25.44 mV**). The 500 km error falls from
**134.45 to 12.08 to 2.51 to 0.32 mV**. Neither establishes the zero target.
The worst closed-patch current discrepancy is **41.87%** in that
27-pattern solve's magnetic field and **1.15%** in an independently refined field
for those exact currents. A controlled shell comparison attributes
most of that difference to the meridional magnetic field space, not
the longitude order or integration rule. The
:ref:`same-rate error budget <igrf-compensated-current-switch>` now bounds
the equilibrated **native** 100 km voltage. The original current space
excludes zero on this drive (**+13.48 to +22.70 mV**). With three finer
FAC patterns free, the fifteen-pattern rates narrow the bound on the same exact
finite equilibrium from **[−56.8, +62.6] to [−11.05, +17.38] mV**.
At least 70 mV of that trial's +88.15 mV native error was therefore
unfinished equilibration. The error is concentrated in the original
currents' response to the *magnetic field of the finer FACs*, not in
their response to the imposed upper drive. At that stage zero remained possible.
The 21- and 27-pattern rates tighten the same native equilibrium
interval to **[−1.05, +7.35]** and **[+1.63, +4.65] mV**.
On the *independent geographic* 100 km circuit the 27-pattern fields
also exclude zero at exact equilibrium of all 5,848 finite equations.
At poloidal degree 208 and toroidal degree 384 the bounds are
**[+0.21, +24.23] mV** on the original fixed drive and
**[+5.24, +15.41] mV** on a diagnostic drive fixed *before* this
solve. On that diagnostic drive all nine combinations of poloidal
degrees 144/176/208 and toroidal degrees 256/320/384 exclude zero;
the weakest lower bound is **+2.86 mV**. More current iterations
alone cannot remove that discrepancy on that field and in that source space.
The observer cutoff matters: raising only the toroidal degree from
208 to 384 changes the fixed-drive equilibrium voltage by
**+26.58 to +34.58 mV**. The bounds do not include the unmeasured
harmonic tail or the error of the magnetic representation; they
do not reject the continuous boundary law.

Testing the new rates against all 3,864 additional FAC patterns still
leaves **83.25%** of the original residual norm on the fixed drive;
**98.55%** of its square is at longitude orders 0–32. Three FAC
shapes selected from the preceding solve, without any circuit data,
span **99.93%** of that remaining squared defect on the new rates.
This identifies a small, reproducible source-space change to test.
It does **not** predict a 99.93% voltage improvement.
Do not use these rates to initialize or certify a physical trajectory.

**Controlled source/field comparison.** The next comparison changes two
things independently: whether three more closed current patterns can
respond, and how well the magnetic field of *every* current is resolved.
It keeps the boundary laws, geometry, radial work rule and physical
circuits fixed. On the previous rates, with the same longitude order
140 and quadrature, 48 → 96 meridional intervals reduces the worst
closed-patch Ampère error from **41.69% to 5.84%**. On these same
patches the transported volume and sheet currents are identical in
both measurements. That isolates a magnetic field error, but fixing it
does not fix Faraday. On the 96-interval field, allowing the three
additional FACs changes the fixed-drive 100 km voltage from **+26.5 to
−168.1 mV**, and the 500 km voltage from **+2.1 to +511.1 mV**.
The represented 250 km current control also fails on the enlarged
rates: **−91.8 mV** in the native field and **−92.3 mV** independently.
Testing that original current's own equation gives **−91.783 mV**.
Separating the applied drive from the six FAC loads assigns **−92.048
mV** to the missing response to the last three FACs alone. Doubling
magnetic field resolution changes the 100 km voltage by about **7 mV**;
adding those FACs changes it by about **−195 mV** on *both* fields.
The 30-pattern current trial is not an acceptable switch solution.
The 39-pattern test above integrates that missing response to each
load. No boundary law or circuit target changes.
See :ref:`the comparison and its decision criteria <igrf-common-field-switch>`.

**Earlier controls over the full 81-drive family.**
All four held-out 250 km loops improve as the current trial increases
from longitude order 64 to 80. Adding the missing toroidal fields
of the five physical compact current pairs and **re-solving** brings
the represented 250 km control from **35.28 to 11.75 mV**. On the
finest trial, the held-out 250 km loops give **7.64, 3.31, 21.08
and 8.02 mV** and both 500 km loops give about **1.50 mV**.
For the 100 km loop the full 81-drive maximum is **99.32 mV** with
both magnetic components observed through degree 208 at twelve support
points. Holding these rates fixed, the eight-point observer gives
**99.58 mV** at 208 and **40.06 mV** when only its toroidal degree
increases to 384. These are different measurements of the same rates,
not a new all-drive solve. No trajectory has been accepted from these
switch checks.

* At 100 km, on a fixed drive, truncating the footprint accounts for
  **+84.244 mV** of the toroidal difference over the whole gap;
  the field difference inside that same band is **−0.145 mV**.
  The separate poloidal comparison on all 81 drives still finds a
  **26.06 mV** difference between the radial spline and Green fields.
  On the earlier rates, extending only the toroidal observer to
  degree 384 reduces the all-drive maximum from 99.58 to **40.09 mV**;
  the limiting drive changes. On that drive the poloidal difference
  is 27.92 mV and the toroidal difference is 1.18 mV. On the **new**
  rates, 28 rather than 14 radial panels reduces the independent
  degree-96 radial difference from **26.06 to 0.41 mV**. The 28-panel
  field has not yet been used in a complete re-solve.
* The whole-gap control confirms that missing compact-source field
  was important for the represented circuit, **not** the cause of
  the remaining 100 km defect. In the actual re-solved field the
  worst finite-area current defect is **19.96%** in wholly closed
  patches (cap and crossing regions: **0.79% and 0.30%**).
  Reconstructing the same currents with more meridional panels gives
  **0.90%** on the closed patches; this does not repair the field
  used to evolve them. The independent magnetic/upper-work check
  resolves the field change at the switch, not time-integrated energy.

See the :ref:`compact-field re-solve <igrf-compact-field-resolve>`
and the :ref:`signed field comparisons <igrf-ribbon-angular-work>`.
The :ref:`direct radial magnetic work <igrf-radial-green-work>`
now isolates a lower-gap field error on three fixed responses:
65.2% of the remaining 28-panel squared field error lies within the
lowest 96 km. No ribbon measurement enters that localization;
the poloidal magnetic work remains restricted to geographic degree 96.
Two successive Green-field corrections now test the currents on three
fixed drives. Neither step uses the circuit error to choose its currents.
On the held-out 100 km loop the worst voltage *within their span* at
toroidal observer degree 208 falls **27.28 → 18.26 → 10.08 mV**.
At degree 384 it rises **16.58 → 20.11 → 25.44 mV**. The circuit,
the three boundary drives and the degree-208 poloidal observer are
unchanged. The two sequences differ because they measure different
toroidal angular bands. The finest measurement does not show
convergence of this voltage to zero.
On the degree-384 maximizing drive for the second correction, the
25.44 mV splits into **+18.06 mV already in the solved field,
+4.89 mV from changing the poloidal measurement and +2.49 mV from
changing the toroidal measurement**. The observer is therefore not
the sole source. The finite-solve enclosure below now excludes a
pure iteration explanation of the 18.06 mV.
Keeping that *same* drive and field for all three sets of rates gives
**+5.22 → +12.12 → +18.06 mV**: the regression did not require a
change of maximizing drive.

On the twice-corrected rates, the closed-patch Ampère defects of the
field used by the solve are **16.28–22.34%**, versus **0.48–1.18%**
when the same currents are independently reconstructed at 128 panels.
The denominator is the largest enclosed current in that region on each
fixed drive. Only the three tested drives were corrected, not all 81.
These fixed-drive contributions and operator maxima must not be
added. Neither validates a time history or its magnetic energy.

A separate source-only projection makes the distinction concrete.
On the degree-384 maximum drive the full held-out footprint sees
**+18.058 mV** in the native field; its charge-preserving projection
into the smooth closed-current tests sees **+0.268 mV** on those same
rates. The difference is **−29.771 mV poloidal and +47.561 mV
toroidal**. A represented 250 km circuit independently reproduces its
own equation within **1.3 µV** on the original and first rates.
Changing one source coordinate at a time assigns **+19.104 mV** to
the apex-radius profile at fixed longitude order and **−1.314 mV**
to the angular tail, with a **+0.00068 mV** perimeter remainder.
Apex radius labels traced field lines; it is not a radial-line
approximation. Holding this field and longitude cutoff fixed, the
smooth 24- and 48-cell tests give **+0.27 and +19.06 mV** versus
**+19.37 mV** for the physical apex lobe. The finer test reveals
work the old test missed; these are not two re-solved voltages.
A second independent adjoint check narrows the fully solved native
voltage on the fixed degree-384 drive from **[−26.08, +62.32] mV**
to **[+4.09, +31.92] mV**. Thus even fully equilibrating the
existing finite current/field equations cannot make this circuit
close on that drive. The enclosure covers iteration error, not
continuum or quadrature error. It tests no fitted voltages and
does not establish full IGRF validity.

A first re-solve that let three finer FAC directions and only three
old response patterns change **failed**. On the same fixed drive
the native 100 km voltage grew **18.06 mV → 1.119 V** and the
independent geographic measurement **25.44 mV → 1.126 V**. The
250 km circuit already represented by an original current also
lost its balance. Its old current equation independently predicts
**101.016 mV**, versus **101.018 mV** on the physical loop.
If the finer amplitudes are frozen but **all original currents and
sheets** re-equilibrate, the native 100 km voltage must fall inside
**[−83.95, +112.25] mV**. That rules out the volt-sized discrepancy
as a property of the fully readjusted old currents, but not a
millivolt-scale failure. Do not use the restricted rates for a trajectory.

**Evidence leading to this decision.** Re-solves and independent
field measurements on the same 81 upper drives distinguish two errors:

* **Current representation.** On the withheld 100 km circuit 3,
  refining 12 to 24 apex-height cells reduces the worst voltage in
  the degree-96 solved equations from 1.883 to 0.0968 V.
  On the drive maximizing the common geographic measurement
  (0.157 V), the solved work is 0.0629 V; 0.0455 V of it is at
  apex-longitude orders above 64. The *represented* control behaves
  differently: a 75.98 V apparent defect at degree 48 falls below
  8 nV when the field is measured at the actual solved degree.
  On three withheld 250 km circuits, almost all the signed solved
  voltage on their respective geographic worst drives is above apex
  order 64 (62, 98 and 97 mV). Only the poloidal field can represent
  that band in these solves; deleting it would not be a physical fix.
  Extending just the toroidal field to order 80 increases those signed
  defects to 87, 139 and 132 mV. Testing the old rates on 704 added
  closed currents gives nonzero combined poloidal and toroidal work:
  the largest missing equation on each drive is at order 66.
  The matched re-solve now isolates its effect. In the same order-80
  toroidal field, allowing these currents reduces the three signed
  250 km defects from 77.40, 126.48 and 121.59 mV to **0.24, 0.60
  and 5.74 mV** on the identical drives. Over all 81 drives, the new
  maxima are 5.08, 1.86 and 16.00 mV. The loops were not fitted.
* **Independent magnetic reconstruction.** At fixed current rates the
  500 km circuit 7 gives 0.0588 V with common global radial sampling
  and 0.174 V with four samples per physical source interval. Most of
  this change is in poloidal degrees 1--144. Neither rule is an error
  bound. An apparent 0.059 V angular tail in an older measurement was
  almost entirely due to mixing integration rules.
  Doubling the samples per physical interval now moves its degree-208
  poloidal voltage map by 95.06 mV; less than 0.001 mV of the signed
  change on that drive comes from degrees above 144.
  With **both** magnetic components at eight samples its total maximum
  falls to 96.09 mV. On that drive 1.54 mV is in the solved field and
  94.55 mV is the difference made by the independent reconstruction.
  On the **new 5,845-current** rates, the eight-point degree-208
  observer gives 50.68, 123.07 and 93.97 mV on the represented
  control, the withheld 100 km circuit 3, and the 500 km circuit 7.
  On the maximizing drive for circuit 7, **93.75 mV** of its
  reconstruction difference is poloidal and **0.27 mV** is toroidal.
  This wide-loop error has now been localized on those same rates:
  changing only the integration of the *regular closed FAC* near
  the lower sheet reduces the worst voltage over all 81 drives from
  **93.97 to 1.70 mV**. Neither separating sheet, the closed logarithmic
  FAC, nor either open cap explains the change. Refining the order
  and bisecting the source interval independently agree. The same
  substitution leaves **115.65 mV** on the 100 km ribbon. On its new
  worst drive 100.38 mV is a difference between *toroidal* fields.
  This tests a particular quadrature error, not all the magnetic
  sources, angular resolution, or a time history.
  See the :ref:`controlled source substitution and signed narrow-loop
  budget <igrf-inner-fac-source>`.
  A separate toroidal integration error is now identified on the narrow
  circuit. Within the same degree-208 band, refining the geographic
  measurement of the actual cap currents removes 98.5–99.8% of its
  difference from the solved field at four radii. A direct longitude
  control identifies underintegration of wide cap footprints. The
  complete loop calculation reduces the 100 km maximum from 115.65 to
  **99.58 mV** (500 km: **1.70 mV**). Two independently refined cap
  integration rules agree within 0.0033 mV on the narrow-loop
  operator. Its worst-drive budget is now +4.43 mV solved, +10.20 mV
  poloidal difference and +84.96 mV toroidal difference. The omitted
  harmonic tail remains a separate signed term. Using common radial
  samples changes the solved toroidal operator by at most 0.351 mV
  on this circuit. On four shells, increasing the geographic degree
  from 208 to 384 reduces the independent difference on a fixed
  drive, but this is not full-gap angular convergence. The narrow
  circuit has **not** passed. See the
  :ref:`same-field decomposition <igrf-ribbon-angular-work>`.
  The five upper groups remain within 0.585% of applied voltage;
  on the weakest wholly closed current group the finite-area Ampère
  error falls from 9.34% to 3.69%, 1.85% and 1.47% as the shell
  field's meridional panels increase from 80 to 96, 112 and 128.
  Direct IGRF evaluation on the four selected closed patches rules
  out the mapped source as the cause there. The complete 12-point
  radial source check gives 99.33 mV rather than 99.58 mV on the
  100 km circuit; the discrepancy survives radial refinement.
  These are independent switch checks, not an accepted trajectory.

At the separately reserved location the worst *solved-field* voltage
falls on all six circuits. On the 500 km height-separated pair it falls
from 0.707 to 0.201 mV, even as the independent voltage grows from
2.91 to 24.77 mV. Of the latter, 24.68 mV is the difference between
the two field measurements **on the same drive**. This distinguishes
the source of the apparent regression; it does not make the field
reconstruction converged. All five upper groups remain below 0.709%;
the transported and curl-inferred radial currents agree to
:math:`1.6\times10^{-8}` at three radii on geographic degrees 1--8.
Those successes do not certify the lower circuits or a trajectory.
See the :ref:`24-cell re-solves and independent measurements
<igrf-bisected-switch-result>`. No current was dropped,
and no eigenvalue was shifted to get a positive energy.

**What the preceding 12-cell trial established.** Completing
the space of balanced currents on the 12-by-32 patch grid gives
0.572 and 1.928 V on the original withheld 100 km circuits; the
exact answer is zero. On the drive producing the latter error,
1.886 V is already present in the solved magnetic work and 0.042 V
is added by the independent field reconstruction. On a circuit
whose source is in the trial, by contrast, essentially the entire
0.231 V is a field-reconstruction difference. Filling the missing
longitude transfers, or just improving the voltage observer, is
therefore not sufficient. At one unchanged pair of footprint
centres the 250 km and 500 km defects are 0.688 and 0.021 V:
spatial scale matters even at the same location.
On the worst 100 km circuit, changing only the *test current* now
locates most of the solved-field error: at the same longitude orders
the 12-cell apex-height basis gives zero to numerical precision,
whereas 24 cells recover 1.876 V of the actual footprint's 1.909 V.
This identifies missing closed-current equations, not a failed
Faraday law or a successful finer magnetic solve. See the
:ref:`signed current-order test <igrf-closed-voltage-spectrum>`.
The upper boundary and broad-scale radial Ampère tests pass on these
same switch rates. This does not establish a consistent steady state
or time-dependent MAGE solution. See the
:ref:`local-pair controls and signed evidence <igrf-adjacent-apex-pairs>`.

**Reference before the local-pair test.** The
3,210-current, degree-96 re-solve reduces the three 500 km defects
from 63.7, 28.2 and 25.6 mV to **5.6, 16.6 and 7.2 mV** with
the same independent degree-208 observer. The exact incremental
voltage is zero on each. On the original four narrower withheld
circuits the worst-drive RMS falls from **1.154 to 0.592 V**, but
the two individual 100 km defects are still **0.604 and 1.175 V**.
The four newly located circuits give **0.027 and 0.355 V** at
250 km and **0.173 and 0.369 V** at 100 km. The latter location
is not observer-converged: adding geographic degrees 177--208
changes the signed operator by up to 0.612 V.
Most of the two 100 km defects are present even before the
independent geographic field reconstruction. We can reproduce this
part from the upper work acquired by the *numerical representation*
of a physically closed test circuit. Re-solving the same equations
with more accurate arithmetic does not remove it.
The return-current balance closes on both legs, and all five
upper-connected groups stay below their 1% criterion on all 25
re-solves. Neither check implies that a lower circuit is correct.
The :ref:`footprint spectra <igrf-fac-footprint-scales>` quantify
which spatial scales each circuit actually samples.
See the :ref:`crossed re-solves <igrf-periodic-current-switch>`.
This is not yet validation of a resistive steady state, a time
trajectory, or MAGE.

For that earlier benchmark, download the
:download:`signed voltages and upper-boundary checks <../validation/igrf_interface_transmission_2026-10-24/crossed-apex-precise-observations-20261125.npz>`
and the
:download:`closed-test projection <../validation/igrf_interface_transmission_2026-10-24/crossed-apex-closed-test-projection-20261125.npz>`.
Both use the same physical drive coordinates and circuit IDs. The
first packet's ``geographic_max_V[1]`` and the second packet's
``projected_work_on_geographic_worst_V`` are the two plotted values.

The current representation matters. With the nominal source rule, on
the remote 500 km loop the
1,940-current base, a 38-current smooth extension, and a further 64
bounded full-circle FAC pairs give **4.79, 7.85, 4.56 V** respectively.
On the other equally wide loop they give **0.38, 0.38, 0.55 V**. With a
fixed 2,042-current space the remote defect is **4.564, 4.556, 4.556 V**
at poloidal solve degrees 48, 60, 72 using the *same* degree-144
observer. The largest change of the signed remote response between 48
and 72 is 0.028 V over all 81 physically normalized drives. It is
0.80 V on the other wide loop: do not extrapolate the remote-loop
conclusion to every observation.

Crossing those three degrees with both toroidal shell rules gives
**4.556--4.590 V** on the same remote loop, with the trial currents
and observer unchanged. The shell rules use 36/48 meridional
intervals and longitude orders 40/48, respectively. From the coarsest
pair to the finest, the signed voltage operator changes by at most
0.141 V there. Its poloidal--toroidal refinement interaction (the
difference of two refinement differences) is 0.0011 V. This crosses
two numerical controls; it is not a bound on every unresolved field.

The represented lower circuit behaves differently. At the same
250 km footprint, with the fine shell rule, its physical voltage defect
drops from 3.55 to 2.97 to 1.25 V at degrees 48, 60 and 72; the coarser
shell gives 3.59, 3.01 and 1.30 V. Its current is already in every
solve and has zero upper electric work. Increasing the magnetic field
resolution helps this circuit substantially, while leaving several
volts on the separate 500 km remote test. These are not interchangeable
convergence failures.

Full-circle closed-current control
----------------------------------

Keep the same 81 upper-gradient drives, both boundary laws and all
1,978 independent currents. On each of 16 equally spaced apex
longitudes choose a compact longitude return :math:`G_j`, proportional
to :math:`(1-y^2)^3` inside its sector and zero outside. With
:math:`u` the apex radius, the signed FAC per :math:`du\,dv` is
:math:`A(u)G'_j(v)` on one leg and its negative on the other. Use
the *same* :math:`G_j` with four apex profiles:

* The smooth unit-integral profile :math:`w` transfers current
  between longitudes.
* Three unit-integral cubic splines :math:`U_i`, centred at
  two, four and six eighths of the closed apex interval, give
  :math:`A=U_i-w`. Each redistributes current in height but has
  exactly zero apex-integrated FAC at every longitude.

The sum of a transfer and a redistribution is a compact
:math:`U_i G'_j` pair. No observed voltage chooses its support or
coefficient. Compare each matched 16-current addition, the three
redistributions together, and all 64 together. Measure the *sum*
of signed poloidal and toroidal flux rates on the four previously
withheld conjugate loops and both 500 km loops. The applied voltage
on each is exactly zero at the switch. The forty upper-connected
loops retain their nonzero applied-voltage reference.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/closed-exchange-voltage-and-longitude-20261125.png
   :alt: Faraday defects on two 500 km closed loops for seven current trials, beside Fourier representation of the remote circuit's current.

   Left: largest absolute defect over the 81 unit drives, measured
   with the independent degree-144 field on each degree-72 re-solve.
   Right: fraction of the squared longitude profile of the *test
   current* represented by Fourier modes. This is not a magnetic
   energy fraction or a prediction of the voltage.

At equal cost (16 currents), transfer alone takes the four-loop
maximum from 5.06 to 3.39 V RMS; each individual height redistribution
gives 4.53, 4.95 or 5.72 V. Combining all 64 does best on the remote
500 km loop but not on the four-loop group. On the combined rate,
the remote 100 km loop worsens from 5.96 to 7.43 V. One cannot infer
uniform convergence from the best group, the best individual loop,
or monotonic growth of the trial space.

The local trial has an exact limitation: :math:`G_j` vanishes at
both edges of its longitude sector, so each new source integrates
to zero *within that sector* at each apex radius. The earlier
global modes do not have this restriction. For the remote 500 km
test, about 31% of the one-sign current instead crosses sector
edges, versus about 5% on the other wide test and less than 0.02%
on the remote 100 km test. This restriction alone cannot explain
all three results. The explicit closed-return trial captures 35%
of the squared remote 500 km FAC density in :math:`du\,dv` (88%
on the other 500 km loop). Allowing longitude Fourier modes through
16, 32 and 48 captures 33%, 92% and 99.6% of the remote *angular*
profile respectively; an eight-cell cubic apex space can capture
99.7% of its *radial* profile if the factors can vary independently.
These are source-space diagnostics, not bounds on Faraday error.

The drive bandwidth matters too. Restrict the *seed* in the imposed
upper potential :math:`B_{0r}^2 Y` to degree 2, 3 or 8, always using
the same 0.15 mV/m physical RMS electric field. The 2,042-current
nominal solve gives 0.77, 1.27 and 4.56 V respectively on the remote
500 km loop. Thus the effect is not confined to the highest driving
mode. The seed degree is neither the current degree nor the degree
of the resulting electric field. For this comparison restrict both
the voltage columns and the physical drive Gram *before* normalizing.

Source refinement is not field refinement. On four IGRF shells,
crossing the quadrature orders in longitude and in turning angle
identifies an error in the latter: in the worst new source, changing
only longitude leaves a 42% discrepancy in the **degree-144 radial
current coefficients**. Increasing turning-angle order from 8 to 14
reduces that discrepancy below 0.03% against the finer rule. It is
not a 42% error in a circuit voltage or in the native shell Poisson
load; that load integrates longitude moments analytically against
its own meridional splines. At the poloidal solve's degree 72,
the largest corresponding error in a tangential divergence-free
current component is 0.091% on these four shells.

To check the effect on the *solve*, let :math:`F` map current
coefficients to their energy-normalized magnetic field and let
:math:`\Delta F` be the change from reintegrating the physical
closed sources. In the prescribed finite field space the exact update is

.. math::

   H_{\rm fine}=H+F^T\Delta F+(F^T\Delta F)^T+\Delta F^T\Delta F .

The last term alone is **not** the work correction. Its positive
Gram does give a norm bound. On the previous 1,978-current solve it
gives a 0.0145% field change (maximum over the drive family divided
by the maximum original rate norm), but permits a voltage change
of more than 20 V on the individual held-out circuits. It therefore
does not rule out a source error in a 5 V discrepancy. The signed
mutual terms and a new solve test that question directly. Reintegrating
the 85 earlier distributed, 38 smooth and 64 localized closed currents
changes the combined solve's signed operator by at most **0.0078 V**
on the remote 500 km circuit (maximum over all 81 normalized drives)
and **0.0135 V** on any of the seven original closed controls. The
remote maximum goes from 4.5561 to 4.5594 V; the four withheld loops
go from 4.0747 to 4.0778 V RMS. This specific source-integration error
is too small to explain their failure. It is not an all-orders error
bound or a change to a boundary law.

One test for both directions of closed mapping
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For this switch only, there is a useful simplification. In the
poloidal/toroidal vector-potential gauge used by the perimeter
observer, the tangential part of :math:`\dot{\mathbf A}` is
proportional mode by mode to :math:`\dot B_r`. The lower normal-rate
*increment* is zero. Hence the increment of each lower magnetic arc
integral vanishes, whichever horizontal direction the arc takes.
The lower electric law has not changed, and the ideal curved gap
legs have zero tangential electric work. For two endpoint
populations :math:`p,q` on opposite sides of a ribbon, Faraday
therefore requires

.. math::

   V_{pq} = \left\langle \int_{0}^{1} \dot{\mathbf A}\cdot d\mathbf x
              \right\rangle_p
           - \left\langle \int_{0}^{1} \dot{\mathbf A}\cdot d\mathbf x
              \right\rangle_q = 0 .

Each integral goes from ionospheric leg 0 to leg 1 on a traced
field line; the brackets average over a *finite* footprint. Only
the difference is the closed-loop observable. Take one old longitude
pair as a signed control. Independently fix a new centre at the
midpoint of the closed apex interval and longitude :math:`5\pi/6`.
Use the same 500 km footprint there for a pair separated in apex
height and another separated in longitude, each with a nominal
600 km separation on leg 0. Compare both geographic observation
degrees on each independently solved current rate. The construction
does not omit the lower electric or magnetic arcs on an arbitrary
steady or time-dependent trajectory.

The old 500 km control has endpoint separations of 742 and 671 km
on the two ionospheric legs; the new apex and longitude pairs have
separations of 607/634 km and 600/652 km, respectively. On the drive
that maximizes the old control's nominal defect, the signed poloidal
and toroidal voltages are -1.29 and +5.85 V. Their sum, not either
individual contribution or the sum of their separate maxima, is the
quantity required to vanish.

On these separately held-out 500 km pairs, the three nominal spaces
give 10.79, 2.11, 1.73 V (apex height) and 1.72, 1.94, 3.20 V
(longitude). The old longitude circuit's signed component operators
replay to within 0.0013 V across all ten trial spaces and both
geographic observation degrees. The choice of arc direction matters:
convergence in one direction does not imply convergence in the other.

There is a simple charge-balanced current space for this test.
Consider a bounded test FAC density :math:`f(u,v)` per :math:`du\,dv` on one leg
with opposite sign on the other, with :math:`\int f\,du\,dv=0`. This last
condition holds for isolated paired footprints; it is not imposed on
the model's complete interhemispheric current. Write
:math:`g(v)=\int_a^R f(u,v)\,du` and choose a smooth :math:`w(u)` with unit
integral. An explicit surface return in the two label directions is

.. math::

   I^u(u,v) = \int_a^u [f(x,v)-w(x)g(v)]\,dx,\qquad
   I^v(u,v) = w(u)\int_{v_*}^v g(y)\,dy .

Then :math:`\partial_u I^u+\partial_v I^v=f`; :math:`I^u` vanishes at both
apex limits, and :math:`I^v` is periodic because :math:`g` has zero mean.
These are transports per coordinate width, not Cartesian current
components. This gives one representation, not a uniqueness claim
about divergence-free surface currents. In a periodic trial use
both sine and cosine for the transfer term; include the longitude
mean in the *zero-apex-integral* term. A pure periodic longitude
derivative would miss that mean. This is a way to vary the existing
FACs, not an additional gap state or change of boundary physics.

For the new meridional test 1.91% of the squared source norm is in
that longitude mean; for the two longitude differences it is zero.
Cross five interior cubic apex profiles and one unit-integral profile
with longitude modes through 48, enforcing the above neutrality.
The squared source fractions captured are 99.35%, 98.54%, and 99.44%
on the existing, new meridional, and new longitude test respectively.
This verifies the proposed trial's *source* coverage on these three
500 km footprints. It is not a re-solve in that trial or an upper
bound on a voltage.

To localize a measured defect, project the *physical test current*,
not its measured voltage. Let :math:`H` be the solved currents' magnetic
Gram, :math:`W_i=(b_i,b_{\rm test})` their mutual energies with the
unfitted closed test, and :math:`c` its magnetic projection. For this switch,

.. math::

   Hc=W,\qquad H\dot x=-e,\qquad
   W^T\dot x=-c^T e .

The true closed test has **zero** upper electric work. Its projected
representative need not: the finite magnetic space includes currents
that reach the upper sphere. The volts on the right measure this
effect. The identity is algebraic; the independent check is the
signed difference between these volts and the geographic Green/Poisson
line integral on the *same* drive and rate. A nonzero native voltage
identifies a current-space error in the chosen finite model; a further
difference in the physical observation is not attributed to that error.
One represented circuit calibrates the sign and self/mutual pairings.
This does **not** mean a physical closed field line carries FAC to the
upper sphere: the leakage is in the magnetic *approximation to a
virtual test current*. Setting its observed voltage to zero by hand
would eliminate the evidence without fixing the trial space.

**Result on the source-refined switch.** For each circuit, choose the
unit upper drive that maximizes its independently measured voltage.
Keep that drive fixed across the row; maxima of the two contributions
cannot in general be added. All entries below are signed volts.

.. list-table::
   :header-rows: 1

   * - Closed test (footprint FWHM)
     - Geographic flux rate
     - Native magnetic work
     - Geographic minus native
   * - Represented lower circuit (250 km)
     - +1.255
     - 0.000
     - +1.255
   * - Remote longitude (500 km)
     - +4.559
     - +4.665
     - −0.106
   * - New apex-height separation (500 km)
     - +1.727
     - +1.747
     - −0.020
   * - New longitude separation (500 km)
     - +3.202
     - +3.179
     - +0.023

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/closed-footprint-work-split-20261125.png
   :alt: The three held-out 500 km circuits acquire nearly all their voltage defect in the current projection. On the represented 250 km circuit the defect is instead in the field reconstruction.

   Both contributions use the same source-refined magnetic rate.
   Native work is zero for the current already in the solve. For the
   three unfitted tests it equals minus the upper electric work of
   their magnetic projections, to the arithmetic accuracy below.

The finite current space misses **25.1%, 29.6%, 18.4%** of the three
unfitted tests' squared native magnetic norms, respectively. Using
only the explicitly closed currents misses 33.8%, 38.2%, 20.3%.
The first comparison allows all currents, including those connected
to the upper load. On the represented control the missing fraction
is zero to roundoff; its residual instead splits into **+0.604 V
poloidal and +0.651 V toroidal**. On the remote loop that same split
of the *geographic-minus-native* difference is −0.132 and +0.026 V.
The discrepancy is not a single scale-independent interface error.

Two independent controls guard this interpretation. Replace the upper
endpoint voltages by surface integrals of the applied gradient against
the actual upper currents, and re-solve for the difference. With either
surface quadrature this changes the four signed geographic voltage
operators by at most **0.00016 V**. Reversing every current coordinate
in an unregularized direct solve changes them by less than **0.00009
V**. An exact-product audit of the stored floats separately measures
the projected-test residual (below 10 nanovolts) and the saved rate's
residual work (below 24 microvolts) on all ten trials. These are bounds
on the tested arithmetic and load differences, not on the continuous
model or the complete trajectory.

The next controlled change is to the closed-current space, not to
Faraday's law: use the full periodic longitude phases with the apex
profiles and both return directions above. Keep the represented circuit
as a separate reconstruction control; adding its current a second time
cannot repair its measured flux. The new sheet transport and the
corresponding two-leg volume source now have independent integral
tests. They reproduce the source coverage above to roundoff. The
separate magnetic test follows below.

Use the periodic trial as a **replacement comparison**, not an
indiscriminate addition. At order 48, at most 0.213% of the squared
angular source norm of any combination of the old sector derivatives
lies outside the Fourier band; for the earlier quadrant splines it
is 0.036%. At a matching finite shell order the old sources and their
Fourier projections have *identical toroidal shell loads*. This follows
from Fourier orthogonality on each traced shell and has a direct
two-leg test. They need not generate identical poloidal fields or
lower sheet currents. These percentages are not bounds on a voltage.

Removing a family is not a repair by itself. In separate source-refined
re-solves the same remote 500 km defect is **8.363 V** with neither
compact family, **7.849 V** with only the 25 quadrant currents,
**4.882 V** with only the 64 sector currents, and **4.559 V** with
both. The corresponding four-loop group gives 5.331, 5.065, 3.520
and 4.078 V RMS: removal helps one observable while hurting another.
At the new site, with the 64 sector currents retained, restoring the
25 quadrant currents improves the apex-height test from 2.127 to 1.727 V
but worsens the longitude test from 1.902 to 3.202 V. The same two
independent geographic observer rows are used on both re-solves.
Use the first of these four solves as the common comparison for the
periodic replacement and retain the other three as controls.

The charge-balanced patch-grid re-solves and the independent
separation of current and magnetic-field errors have their own
record:

.. toctree::
   :maxdepth: 1

   igrf_closed_current_validation

.. _igrf-periodic-current-switch:

Crossed periodic-current and magnetic-field re-solves
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Retain the same upper-gradient switch, the 81 independent physical
drives and the 1,953 common currents. Cross two apex resolutions
(4 or 8 cells) with three maximum longitude orders (16, 32, 48).
The coarser unit-integral cubic is exactly the weighted sum
:math:`(1,4,6,4,1)/16` of five finer cubics; this identity holds both
for its FAC and its sheet return. Reuse the 32 longitude transfers
already in the common space. Re-solve all seven trials at poloidal
field degrees 48, 60 and 72; keep the toroidal shell at order 48.
No circuit observation chooses a current, coefficient or forcing.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/periodic-current-convergence-20261125.png
   :alt: The remote circuit improves from about eight volts to 0.21 V only when both apex radius and longitude are refined. All three finest geographic measurements exceed their native work on the same drives.

   Left: independently observed voltages at poloidal degree 72; each
   is the maximum over upper drives of unit surface RMS. Right: keep
   the same maximizing drive for both measurements of each circuit.
   Its physical applied voltage is zero. These are switch rates, not
   changes obtained by differencing two time samples.

At four apex cells even longitude order 48 leaves **5.588 V** on the
remote 500 km circuit. At eight cells, orders 16, 32 and 48 give
**6.726, 0.227 and 0.206 V**. Increasing either resolution while
holding the other coarse would have missed the improvement. At order
48, replaying the *old* three worst drives gives **−0.173, −0.047
and +0.049 V** rather than +4.559, +1.727 and +3.202 V.
The positive headline values instead maximize over all drives anew.
The field of the retained currents accounts for 99.94%, 99.81%
and 99.94% of the three tests' squared native norms, respectively.
The actual induced native voltages on the three independent worst
drives are only **0.038, 0.005 and 0.019 V**. Their signed differences
from the geographic observations are **0.168, 0.233 and 0.097 V**
(geographic minus native). The largest singular value of the four
narrower held-out rows, divided by two to give RMS, drops from
4.078 V in the previous compact trial to **1.047 V at order 32**
and **1.255 V at order 48**. This is not uniform convergence.

The remaining wide-loop differences are not explained by simply
retaining more angular terms in the poloidal field. From solve
degree 60 to 72 the signed voltage operators on those three loops
change by at most 0.0015 V. On the independently selected drives,
the poloidal geographic measurement through degree 72 minus the
native degree-72 work is **+0.183, +0.146, +0.084 V**; adding
geographic degrees 73–144 changes each signed poloidal contribution
by less than 0.0002 V. This isolates a same-band difference; it
does not by itself distinguish radial field error from source or
perimeter integration. The geographic toroidal contribution and the
native projection need not vanish separately.

For scale only: the separate geographic poloidal and toroidal voltage
operators have norms of about 27, 40 and 20 V on the three wide
circuits. The norms of their sums are 0.76%, 0.59% and 0.57% of the
larger constituent norm on each circuit. These are *not* relative
errors against the applied closed voltage (which is zero), nor a
criterion chosen after the calculation to declare success.

Checks on the controls: the reassembled original 1,993-current
poloidal work differs from its archive by :math:`3.85\times10^{-15}`
in relative Frobenius norm. Two independent constructions of the
same remote circuit agree within 0.0012 V on the finest rate.
All five upper groups at all 21 re-solves and both observer degrees
are below 0.85% of maximum applied group voltage (0.59% for the
finest re-solve and observer). Increasing the periodic source
quadrature **in the observer** changes any of the ten finest closed
rows by less than 0.00004 V; this is not a source sensitivity
bound for the magnetic solve.

**Radial field versus radial source.** On the very same 2,502-current
rate, hold the four reciprocal tests, geographic degree 72, all
angular source rules and the independently sampled radial source fixed.
Evaluate the poloidal work with the analytic zero-normal Dirichlet
Green field and with 14, 28 and 56 radial spline panels. Even using
the *original* 14-panel field and its original test integration,
changing from the native source evaluation to the 80-node geographic
source gives **+0.18282, +0.14893, +0.08437 V** on the three wide
worst drives; the corresponding analytic differences are +0.18285,
+0.14562 and +0.08446 V. Across all drives the 56-panel field agrees
with the analytic field to **0.000040 V** on all four tests. Thus the
radial field inverse is not the main origin of these particular
poloidal differences. The two source evaluations still differ in
both radial sampling and angular integration; this result alone
does not select the more accurate one.

Increasing the independent global source sampling from 80 to 160
radial nodes moves the analytic voltage operator by at most
0.00041 V on the four tests; from 160 to 240 it moves by less than
0.000009 V. Its signed wide-loop differences from native work remain
+0.18288, +0.14584 and +0.08423 V. On the original radial nodes,
an independent replay reproduces native poloidal work within
:math:`4.4\times10^{-10}` V. Changing the angular quadrature alone
(including 176 to 352 longitudes) changes each wide-loop operator by
less than :math:`10^{-9}` V. These tests rule out angular sampling
as the explanation of the same-band discrepancy on these circuits.

There is a useful physical separation: with the same 14-panel radial
field and reciprocal circuits, the original 83 mapped volume and
sheet current coordinates account for **+0.18286, +0.14928 and
+0.08414 V** of the source difference on the three worst drives.
The combined contribution from the remaining currents is below
0.000011 V on **every** unit drive on these four circuits. Thus the
target for the poloidal correction is the radial integral of that
particular source family. Replace its weak loads before calculating
the field energy; keep its self and mutual terms with all other
currents. No electric boundary law or number of unknowns changes.

For the toroidal field, keep the same currents and joined-shell
resolution (48 meridional intervals and longitude order 48). Adding
the true footprint edges while keeping the coarse radial rule does
not suffice: on the apex-separated drive the signed geographic-minus-
shell difference increases from +0.087 to +0.195 V. On those same
edges increase the radial quadrature from global/minimum panel orders
64/4 to 96/8. The geographic-minus-shell **operator norms** on the wide
circuits then fall from 0.049, 0.088, 0.022 V in the original rule to
**0.0022, 0.0043, 0.0009 V**. The represented 250 km control still
differs by 0.325 V. These are revised measurements on one rate, not
a re-solve with a revised toroidal energy.

**Which radial intervals?** Independently apply the three wide circuits'
worst drives directly to the original 83 currents and integrate the
signed voltage on each of the 30 disjoint radial intervals. The first
interval spans **0–382 km above the ionosphere**. Its contribution to
the coarse-to-refined difference is **+0.16088, +0.14776, +0.07177 V**;
the interval from 421 to 764 km adds +0.02093, +0.00505, +0.01182 V.
The sum reproduces the separate source-coordinate calculation to
within :math:`7\times10^{-10}` V. The six-point integration on the
wide lower intervals under-resolves this source. This is neither a
measurement at the sheet nor evidence for a new physical singularity.
Doubling that panel order does **not** converge monotonically: at
order 12 the changes from order 6 on the wide drives are +0.31110,
+0.30054 and +0.15662 V, overshooting the independently refined
+0.18286, +0.14928 and +0.08414 V. A two-level comparison of that
rule alone would have given the wrong impression of the correction.

As a check without any radial interpolation, integrate the mapped
currents directly at positive Gauss points in
:math:`r=I+(R-I)\sin^2 a`, where :math:`I,R` are the boundary radii.
This changes only the integration variable; all currents still follow
the traced IGRF lines. Use eight nodes per panel, preserve the field
knots and add 12, 24, then 48 equal panels in :math:`a`. On the
corrected rates, the largest difference from the 240-node interpolant
on any of the four tests and all 81 drives is **88, 0.493, then
0.049 microvolts**. The corrected solve uses 160 radial samples
for those 83 mapped sources, versus 180 previously; the finer
positive rule is a check, not an additional simulation grid.
This corroborates the source correction, not the angular field
resolution or the accuracy of every circuit.

**Change the solve, not just the measurement.** For the original
83 currents, integrate the interpolant of
:math:`\sqrt{R-r}\,j_{\rm DF}` on 160 radial nodes onto the unchanged
14-panel field space. Retain the support-split loads of the other
currents. Separately, integrate the complete toroidal work over
169 shells, split at the *source* support edges and apex knots,
not at the locations of the three observing circuits. On each shell
use the same square root of the Poisson inverse for every current.
The original one-shell self and mutual blocks are reproduced within
:math:`2\times10^{-15}` relative at the same radius and weight.

Independent maximum absolute Faraday defects over all 81 drives, in
volts, on the same three 500 km circuits:

===========================  ================  ==========  ==============
Magnetic work in the solve   Remote longitude  Apex pair   Longitude pair
===========================  ================  ==========  ==============
Original                     0.20603           0.23791     0.11586
Reintegrate poloidal only    0.03871           0.08974     0.03673
Reintegrate toroidal only    0.13468           0.11274     0.06680
Reintegrate both             0.06369           0.02896     0.02549
===========================  ================  ==========  ==============

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/periodic-radial-work-and-faraday-20261125.png
   :alt: Most of the signed source-integration error accumulates in the lowest 382 km. Reintegrating both poloidal and toroidal work lowers the largest Faraday defect on each of the three independent 500 km circuits.

   Left: each step is credited at the end of its radial interval;
   it does not localize the error within that interval. Each circuit
   uses its original physical worst drive. Right: re-solve under the
   same boundary laws and maximize the independent degree-144 voltage
   measurement over all drives anew. The two single corrections are
   controls, not successive steps.

With both changes, the native projected-current work on the same three
physical worst drives is +0.06129, +0.02575, +0.02525 V. The remaining
wide-loop error is now largely present in the projected equation
itself. Re-applying the independent 240-node source measurement with
the same radial spline and test to the **new** rates differs from the
repaired poloidal work by less than **0.0000033 V** on all four tests
over the complete drive space. All poloidal work between two unchanged
currents is preserved in each field band. On the represented narrow
control (zero native work), the geographic poloidal and toroidal
measurements still differ from their respective refined references by
about +0.233 and +0.262 V on its physical worst drive. These are
magnetic reconstruction errors, not a missing applied voltage.
Every upper group is below 0.584% on its own degree-176 observation.
Over all 21 corrected re-solves the worst upper group is below
0.6771% of its applied-voltage scale.
The four narrower tests go from 1.255 to 1.281 V RMS at geographic
degree 144. Some observation and field cutoffs are still too coarse:
changing only the geographic observer from degree 72 to 144 changes
the three wide *signed operators* by up to 0.081, 0.188 and 0.026 V.
The following comparison therefore changes the observer on the saved
rates. No full time evolution is being validated by this table.

**Independent observation refinement on the same rates:** reconstruct
both signed flux components in geographic bands 145–176 and 177–208.
On the 500 km circuits the jointly corrected maxima at degree 176
are 0.06374, 0.02857, 0.02568 V, and at 208 they are **0.06373,
0.02820, 0.02562 V**. The last change of the *entire signed operator*
has norm 0.00044, 0.00100 and 0.00020 V, respectively. The same
degree-208 measurements on the previous solve are 0.20591, 0.23710,
0.11608 V. Thus the source correction still improves all three when
the observation changes. These two refinement steps are an empirical
check, not a rigorous bound on all higher harmonics. See
``periodic-geographic-wide-cutoffs-20261125``.

The corrected solve also distinguishes two refinements at *fixed*
degree-144 observation. With eight apex cells and current longitude
order 48, increasing the solved poloidal degree 48 → 60 → 72 reduces
the four narrower circuits' worst RMS from 3.439 → 2.035 → 1.281 V.
At solved degree 72 and eight cells, increasing current longitude
order 32 → 48 instead changes 1.063 → 1.281 V. At four cells and
order 48 it is 3.683 V. The field improvement is real, but changing
one current resolution alone is not monotone. At the finest choice
the two 100 km tests reach 2.139 and 1.723 V individually, versus
0.417 and 0.555 V on the two held-out 250 km tests. These individual
maxima can occur on different drives; the group RMS uses one common
drive.

**Where does the narrow-circuit defect enter?** Keep every corrected
switch rate fixed. For each held-out loop compute its magnetic mutual
work row :math:`W` against all trial currents, without putting the loop
in the solve. If :math:`Hc=W^T`, the projected test acquires upper
work :math:`-c^Te=W\dot x`, although the *physical* closed loop has
zero applied voltage: its best magnetic approximation can mix in
some current connected to the driven upper boundary. Tightening the
linear solver cannot remove this work. Independent geographic flux
minus this native work measures the field-reconstruction difference. Use
the same drive for every term in each row:

======================  ============  ===========  =================  ===============
100 km apex longitude   Field cutoff  Physical, V  Projected work, V  Difference, V
======================  ============  ===========  =================  ===============
0.7 rad                 144           2.1395       0.9390             1.2005
0.7 rad                 208           1.8298       1.2032             0.6267
4.6 rad                 144           1.7226       1.6808             0.0418
4.6 rad                 208           1.7347       1.7251             0.0096
======================  ============  ===========  =================  ===============

The two paths have the same apex radius, 1.45625. Each row uses its
*own* worst geographic drive. The native operator does not change
when the observer changes; the drive selected by the observer can.
Across all drives, magnetic and electric evaluation of the projected term
agree to **0.000000044 V** on every circuit. The native trial
misses 18.45% and 19.33% of the two tests' *squared magnetic norms*;
these percentages are not voltage errors. For the four narrower
loops together the physical, projected and difference operators give
1.154, 0.924 and 0.556 V worst RMS at degree 208. These three norms
cannot be added: their maximizing drives differ. Both a current-space
limitation and a reconstruction difference remain; a better
geographic observer alone cannot repair the projected equation.

Across cutoffs 144, 176 and 208, the four-loop worst RMS is
1.281, 1.186 and 1.154 V on the corrected rates, versus 1.255,
1.153 and 1.121 V on the previous rates. The last change in the
*signed* operator on the two 100 km loops is still 0.249 and
0.171 V; a nearly unchanged maximum on the second is not proof
of observer convergence. On the first loop's degree-208 worst drive,
the 0.627 V reconstruction difference is 0.330 V poloidal plus
0.297 V toroidal. On the second loop the reconstruction difference
is 0.010 V on its worst drive, but can reach 0.117 V on other
drives. Even restricting the upper seed to degree two at fixed
electric RMS leaves 0.409 and 0.374 V on the two paths.

For an inspectable record, ``periodic-circuit-resolved-budget-20261125.npz``
contains the signed voltage row for every drive, circuit and cutoff;
the two magnetic components; the independently projected upper work;
and the physical drive Gram matrix. Its companion JSON gives the
footprints, units, provenance and checksum. No artificial voltage
scale is assigned to a circuit whose imposed increment is zero.

There is a spatial reason to test current representation near the
outermost closed apex cell. Its lower edge is 1.44003. Integrating
the known compact footprint density puts **93.7% and 94.6%** of
each 100 km end's current in that one cell. There, only the outermost
interior cubic and the common smooth profile contribute in the new
apex family. The original FACs are still retained. This is evidence
about spatial coverage, not a new condition at the separator. The
independent ``closed-exchange-directional-coverage-20261125`` source
analysis provides a cross-check: eight apex cells capture 25.4% and
24.6% of these radial profiles' squared norms, versus 73.9% and
72.2% at sixteen cells. Independently, longitude order 48 captures
only 31.5% and 36.7% of their squared longitude profiles. Those are
norms of the test **source**, not of its magnetic field, and neither
predicts the voltage by itself. Refining only one direction is not a
balanced test. See
``periodic_footprint_work.py`` and ``periodic-circuit-projection-20261125``
for the signed voltages and controls.

A low-cost source-only control compares knot placements before another
magnetic assembly. Fix the apex-integrated transport at each retained
longitude, and minimize the radial density error in the physical
source measure :math:`du\,dv`. For the two 100 km ends the relative
radial errors are 86.6%, 87.0% with eight uniform cells. Bisecting
the two cells at each end reduces these to 53.1%, 54.7% with nine
zero-integral profiles; sixteen uniform cells give 51.2%, 52.8%
with thirteen. The full doubling is appreciably better on the
250 km controls. The nested bisections preserve the endpoint
conditions and require neither a field singularity nor a voltage
fit. These are density errors, not lower bounds on the Faraday
voltage. Reproduce with ``closed_fac_coverage.py --end-cells``.

The crossed solve uses 2,502, 2,694, 2,890 and 3,210 independent
currents for (8 cells, order 48), (8, 64), (12, 48) and (12, 64).
The twelve cells bisect the outer two intervals at **both** ends.
Exact knot insertion reproduces the old FAC density and its return
sheet; the 32 shared longitude transfers enter once. As a separate
source check, choose seven transfer and redistribution modes, including
the mean and both high-order phases, on three actual IGRF shells.
At geographic degree 96, compare the assembly's 14 turning-angle
nodes per interval and 288 longitudes with 30 and 448. The maximum
relative change in the angular field norm is
:math:`3.93\times10^{-10}` for radial current and
:math:`5.38\times10^{-10}` for the divergence-free tangential
current. Raising only longitude sampling doesn't remove this small
difference; raising only turning-angle order to 22 reduces both
changes below :math:`8\times10^{-13}`. This checks the selected
sources, not the voltage or the energy of a re-solved trajectory.
See ``crossed-apex-geographic-source-20261125``.

The two directions of current refinement do not have the same
effect. Hold poloidal field degree 96, geographic observer 208 and
longitude order 64 fixed. Bisecting the end intervals in apex
height reduces the two original 100 km defects from 1.539 and
1.736 V to 0.604 and 1.175 V; the second new 250 km defect goes
from 0.923 to 0.355 V. With the finer apex knots *already in
place*, increasing longitude order 48 to 64 changes the signed
operators by only 0.0224, 0.0152 and 0.00132 V, respectively,
over all allowed drives. This is a comparison of re-solves, not
a fit to any of these circuits.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/crossed-apex-current-refinement-20261125.png
   :alt: Independently measured voltage defects for four finite IGRF circuits. Refining the apex-height intervals produces much larger changes than raising longitude order.

   Each panel shows a fixed physical circuit, not a grid of points
   on the ionosphere. Each cell is a separate re-solve with a
   different current space and the same boundary law, poloidal
   field degree (96), and independent measurement degree (208).
   Values are volts; all panels share one logarithmic colour scale.

Field and current refinement must still be coordinated. With all
3,210 currents in place, the independent defect on the represented
250 km control is 36.13, 20.95, 0.140, 0.064 and 0.043 V as the
poloidal solve degree increases from 48 through 96. Conversely the
second original 100 km circuit changes only from 1.189 to 1.175 V
over degrees 72--96. On the three wide circuits the last geographic
observer increment (177--208) has operator norm 0.46, 1.00 and
0.21 mV. The 84--96 poloidal increments on those same wide circuits
are at most 0.17 mV, but the 8--12 apex-cell increments at fixed
order 64 are still 64.9, 34.4 and 22.9 mV. Thus the smaller final
wide-circuit defects do **not** establish apex-current convergence.
On the two original 100 km circuits the last observer increment is
still 0.257 and 0.174 V. On the newly shifted 250 km circuit 11,
the last apex, longitude, field and observer changes are, respectively,
0.658, 0.0013, 0.0027 and 0.0285 V. These are norms of changes of
the *signed operators*, not differences of separately maximized norms.
These last increments measure one band, not the whole unmeasured
tail. Closed-current conservation over all six footprint/leg
combinations holds within :math:`4.1\times10^{-15}` on all 25
re-solves. The largest independent upper-group defect is 0.690%.
See ``crossed-apex-switch-20261125``, ``crossed-apex-current-balance-20261125``
and ``crossed-apex-independent-circuits-20261125``.

Where does the remaining voltage enter? Use the *same* maximizing
drive for each physical circuit, keeping both magnetic components
signed. On the two original 100 km circuits, directly pairing the test
current with the solved magnetic field gives **0.575 and 1.171 V**.
Replacing this work by the independent geographic flux integral changes
the poloidal part by −0.032 and +0.016 V, and the toroidal part by
+0.061 and −0.012 V, respectively. These sums recover the observed
0.604 and 1.175 V. The corresponding split on the more difficult
of the two new 250 km circuits is 0.289 + 0.066 − 0.001 = 0.355 V
(rounded). In contrast, the represented control has zero native
work to the quoted precision: its 0.043 V comes from the independent
reconstruction. Refining the observer addresses a different error
on these two kinds of circuit.

There is also a numerical precision limit on the finest current trial.
Reverse all 3,210 coordinates without changing a single physical
current. Ordinary diagonally scaled Cholesky changes the two 100 km
signed voltage operators by up to 0.0305 and 0.0102 V. At fixed
longitude order, adding the end knots reduces the estimated reciprocal
1-norm condition number of the scaled magnetic work from
:math:`1.27\times10^{-15}` to :math:`2.88\times10^{-17}`; raising the
longitude order itself barely affects it. The most sensitive
coordinates are in the inherited broad-current and low-order transport
families. A small magnetic norm does not mean that a physical current
may be deleted.

Repeat the finest solve for all 81 imposed gradients, evaluating the
residual against the *separately stored* poloidal and toroidal work
with compensated products and sums. Use the original Cholesky factors
for corrections; no equation, current, or singular value is removed.
After eight corrections, applying each separately solved rate to
all thirteen independent circuits gives agreement within 19 nanovolts
between orderings. The largest change from the original ordering
is 0.0050 V. The two original 100 km voltages become **0.605 and
1.178 V**, of which **0.576 and 1.174 V** are present in the native
magnetic work on their respective worst drives. The same corrected
rates give independent upper-group defects of 0.103--0.572%.
This tests arithmetic
on the stored forms, **not** the accuracy of forming either magnetic
Gram matrix or the completeness of the current space. See
``crossed-apex-coordinate-reversal-20261125``,
``crossed-apex-source-conditioning-20261125``,
``crossed-apex-accurate-full-drive-rate-20261125`` and
``crossed-apex-precise-observations-20261125``.

To check formation of the magnetic work itself, reverse the order
of operations. Combine the signed sources of a given rate first; solve
the radial poloidal field and the joined toroidal Poisson problem on
all 191 physical shells; take the field inner products last. This
retains all cross terms. Compare with applying the stored poloidal
and toroidal Gram matrices to the same currents. For the worst drive
of each of circuits 2, 3, 7 and 11, the total squared magnetic-rate
norms agree within 1.8 parts per million and all thirteen native
magnetic pairings agree within 21 nanovolts. The comparison is much
less favourable on tiny differences: 1.71% on the degree-84 to
96 rate difference for circuit 3, and about 15% on the small
independent remainders of the two poorly separated currents 48 and
103. These are magnetic norms of *rates*, not time-integrated energy.

Minimize the same physical work again along just those two suspect
directions, using the field-first mutuals and the unchanged electrical
load. The resulting corrections to the two original 100 km voltages
on their respective worst drives are −0.0189 and +0.0027 V; the
largest change across all thirteen circuits and four selected drives
is 0.0326 V. A third control direction changes that maximum by less
than 0.00005 V. This is a restricted variational check, **not** a
global re-solve with all dense-Gram errors removed. Preserve small
independent physical fields before forming squared norms; do not
discard either physical current as redundant.
See ``crossed-apex-direct-poloidal-work-20261125``,
``crossed-apex-direct-full-work-20261125``, and
``crossed-apex-field-first-correction-20261125``.

Why can a physically closed test see an upper electric drive? Let
:math:`H` be the full finite magnetic work, :math:`r` the solved
current rate and :math:`e` the upper work on the trial currents;
:math:`H r=-e`. For an independently chosen closed test :math:`q`,
compute its mutual magnetic work :math:`W_q` with those currents.
Its best approximation in magnetic energy has coefficients
:math:`c` satisfying :math:`Hc=W_q^T`. Symmetry then gives

.. math::

   W_q r = -c^T e .

The **physical** closed test has zero upper electric work. Its
**projection** need not: the trial also contains currents reaching
the upper boundary. This does not open an actual IGRF field line.
On the two original 100 km tests, 6.56% and 8.28% of the squared
test field in the finite magnetic form lie outside the full trial.
Restrict the projection to 1,322 explicitly closed currents: these
fractions become 6.65% and 8.44%, and their upper work is identically
zero. The other trial currents gain relatively little test-field
energy but change the boundary work appreciably. On all thirteen
circuits the upper-work prediction from the full projection and
the native magnetic pairing agree within 2 nanovolts; the separate
geographic measurement does not assume this identity.
See ``crossed-apex-closed-test-projection-20261125``.

Are the four 100 km tests missing one common current? The magnetic
inner products of their unresolved fields are
:math:`S=K-WH^{-1}W^T`, where :math:`K` is the mutual and self work
of the *physical tests*. Normalize each unresolved field to unit
norm. The largest absolute off-diagonal overlap among the four is
0.051; the four eigenvalues are 0.936, 0.999, 1.007 and 1.057.
Reversing the trial order changes no normalized overlap among the
twelve unrepresented circuits by more than 0.000026. Within this
field model the four defects cannot all be identified with a single
missing field direction. This does not count missing continuum
degrees of freedom. See ``crossed-apex-unrepresented-fields-20261125``.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/crossed-apex-projected-circuits-20261125.png
   :alt: Independent geographic flux rate versus minus the upper work on a projected closed circuit. They nearly coincide on the worst 100 km circuit but not on the represented control.

   Each pair uses its own worst physical drive, the same for both
   markers. Circuit labels give nominal footprint width and path ID.
   The panels use different voltage scales. Zero is the physical
   target. Neither marker is fitted to the other.

The next discriminating experiment is a geometry-chosen set of
locally supported closed current pairs across the closed region,
not a current centred on a failed measurement. Changing a longitude
label from Fourier to a compact function cannot by itself add shell
information: that shell sees only its retained Fourier moments.
Choose physically distinct apex profiles within the current shell
band, or refine the field and current bands together. Form the new
magnetic fields and independent increments before taking inner
products, retain their mutual work with the existing currents, and
re-solve under the unchanged boundary laws. Score the 250 and 500 km loops
as well as the 100 km ones, keeping source, field, and observation
refinement separate. A smaller algebraic or projected residual alone
is not a reason to begin the time-history validation.

For all 83 inherited FAC/sheet sources, change only the radial
quadrature from 160 to 240 points at the same geographic degree 96.
For each degree, measure the load difference with the inverse of
the same radial field stiffness used for the solve, including the
Schmidt magnetic-energy factor. The largest relative field-norm
change of any nonzero column is :math:`4.06\times10^{-10}`; two
columns have exactly zero poloidal load under both rules. For the
inherited part of the previous 81-drive solution the largest field
change is :math:`7.76\times10^{-15}` of the largest fine field norm.
On the new degree-96, 3,210-current rate this ratio is
:math:`1.10\times10^{-15}`.
This checks the radial **source integral on the given field space**,
not the radial field space itself or the whole new solution.
``crossed-apex-mapped-source-norm-20261125`` keeps both Gram
matrices and input hashes. Reproduce with
``periodic_radial_reconstruction.py --compare-loads COARSE FINE SWITCH``.

Holding the old physical rates fixed and inserting the new knots
changes none of the nine signed degree-208 voltage operators by more
than :math:`1.29\times10^{-8}` V. Re-solving all 21 *old* work
systems with general knot insertion changes no closed voltage by
more than :math:`1.05\times10^{-7}` V. Thus the change in how the
same currents are indexed or observed can be separated from the
effect of adding genuinely new currents.
See ``crossed-apex-fixed-rate-observation-20261125``.

At the common 2,502-current trial and poloidal degree 72, re-solve
with **only the toroidal work** changed. Pull its self and mutual
terms back by exact knot insertion; keep all physical currents and
the electric load fixed. The two newly located 250 km circuits
change from 0.03913 and 0.90151 V to 0.03896 and 0.90072 V at
geographic degree 208. On the second, the largest change of the
signed voltage over *all* drives is 0.00132 V. The same toroidal
change lowers one original 100 km defect from 1.830 to 1.680 V
but leaves the other at 1.739 V (previously 1.735 V). Thus this
refinement of the toroidal field is not sufficient, and its effect
is not uniform around the sphere. With the very same rates the five
independent upper groups have relative defects between 0.107% and
0.584%, below 1%. The signed rates and closed voltage operators
are in ``crossed-apex-common-toroidal-control-20261125``.

To separate the two field integrations, also re-solve under all four
combinations of the previous/refined poloidal and toroidal work
on these **same 2,502 currents, at degree 72**. Changing the
poloidal quadrature alone changes none of the thirteen signed
closed-circuit operators by more than 0.000413 V. With the toroidal
quadrature alone the largest change is 0.309 V, on the first
original 100 km circuit; on the second it is only 0.0085 V.
These are changes at a *fixed field cutoff*, not evidence that
degree 72 suffices. All upper groups remain below 0.585% in all
four cases. See ``crossed-apex-common-field-crossover-20261125``.

On the 13 distinct observing circuits (including the four shifted
locations), sample both legs at each footprint centre and four
interior offsets, from apex to ionosphere. Compare the traced
tangent with the degree-13 background evaluated at each position.
Over 1,820 samples the largest sine of the misalignment angle is
:math:`1.81\times10^{-7}`; signed magnetic flux per unit tube-label
area, :math:`B_0\cdot(X_\beta\times X_v)`, changes by at most
:math:`3.29\times10^{-7}` relative to its apex value. The cross-sections
are not assumed horizontal. These test the traced background, not
Faraday induction. See ``crossed-apex-physical-tubes-20261125``.

.. _igrf-fac-footprint-scales:

How narrow are the voltage tests, in geographic rather than apex
coordinates? On each ionospheric leg, let :math:`f=dI/d\Omega` be
the signed current density of the two footprint ends. Integrate its
Schmidt-harmonic moments on the traced sphere and compare the
cumulative squared norm with the independent area integral
:math:`\int f^2\,d\Omega`. This includes overlap of the two ends.
At degree 96 the four 500 km circuits retain 99.80--99.93% of
their source power across the two legs. For the four 100 km circuits
the range is just 18.0--29.3%; even degree 208 retains 59.4--80.9%.
The width is set on the first leg. For the narrowest conjugate
example, the local across-arc widths at the two ends are only
69 and 65 km, using the same traced metric that defines the
nominal footprint.
The 250 km footprints span 73.4--90.2% at degree 96 and exceed
99.7% at 208. Raising the spatial quadrature from 18 to 30 changes
no reported fraction by more than :math:`2.4\times10^{-9}`.

The equivalent diagnostic in *apex labels* gives a different
quantity: the FAC density per :math:`du\,dv`, projected on the explicit
periodic closed-current family alone. At 12 apex intervals and order
64, 56.1--64.0% of the *four 100 km test currents'* squared density
lies outside the retained longitude orders; another 1.7--13.0% lies
inside those orders but outside the apex profiles. These terms add
because the longitude bands are orthogonal. On the four 500 km tests
the corresponding total is below 0.6%. The full solve also contains
older tube, cap and separating-sheet currents. In particular,
the represented 250 km control is in the full trial exactly even
though this periodic family alone misses some of its source.
Do not choose a magnetic voltage tolerance or a refinement direction
from these density fractions. See ``crossed-apex-bounded-source-scales-20261125``.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/crossed-apex-footprint-scales-20261125.png
   :alt: Cumulative geographic FAC power versus degree; 500 km footprints are nearly captured at degree 96, while 100 km footprints are not even fully captured at degree 208.

   Lines show medians, bands span locations and both IGRF legs.
   The vertical line marks the highest poloidal degree in the crossed
   solve. The FACs themselves live in field-line coordinates. These
   are spectra of the **test currents**, not voltage errors:
   the magnetic field can be smoother than its localized source.
   The exact closed-circuit switch condition remains zero at every
   width. Reproduce with ``closed_fac_coverage.py --geographic``
   and ``plot_periodic_current_validation.py footprint-scales``.

An energy check can distinguish a small *global* change of rates
from a large error in a local voltage. For nested rates in the same
magnetic form, let :math:`D=R_f-R_c`. Orthogonality gives
:math:`R_c^T H D=0` and electric work gives
:math:`D^T H D=-D^T E`, where :math:`E` contains the fixed upper
electric loads. On the previous degree-72 re-solves, increasing
longitude order 32 to 48 at eight apex cells gives a largest rate
difference of 0.0564% of the largest fine rate, measured in the
same magnetic norm over the same drives. Moving from four
to eight apex cells at order 48 gives 2.16%. The two work identities
hold within 0.030% of the change Gram matrix on all five comparisons.
Thus a small global rate change did not guarantee accuracy on the
100 km circuits. This is a test of nested rates, **not** the energy
balance of a time history. See ``periodic-nested-magnetic-rate-work-20261125``.

Splitting the toroidal work integral at the **test** footprints, in
addition to the solve's existing source edges, changes the signed
operator by at most **0.00081 V** on any of the nine circuits. The
two 100 km changes are below 0.00052 and 0.00032 V across *all*
81 drives. This rules out radial quadrature of these virtual test
currents as an explanation for the volt-scale defects. No test edge
was added to the magnetic solve.

There is a contrasting control that requires **no added test
current**. The represented 250 km circuit has zero projected voltage
at all three solved poloidal degrees. With the corrected sources and
the same degree-144 observer, its independently measured defect goes
from 5.780 to 3.037 to 0.555 V at solved degrees 48, 60 and 72.
The remote 100 km test instead changes only from 1.764 to 1.731
to 1.723 V. A field-space refinement and a current-space refinement
do not correct the same error.

As a separate continuity test, integrate the periodic family's
FAC over each of three finite footprints, and integrate the
Cartesian sheet-current outflow around the actual traced edges in
both hemispheres. Include the 32 transfers shared with the original
trial exactly once. Over the 81 drives, the norm of the imbalance
divided by that of the enclosed current is below
:math:`4.1\times10^{-15}` on every patch and every re-solve. The
patches include one across longitude zero and one near the separator.
This checks the newly used closed return currents, **not** the
pre-existing singular sheet or the full magnetic Ampère equation.
The ``current-balance`` command of ``periodic_current_solve.py``
records both integrals in the switch's current-rate units in
``periodic-switch-current-balance-20261125``.

Large individual current coefficients do not, by themselves, show
that a voltage is lost to roundoff. Reversing all 2,502 coordinates
and re-solving changes the three wide physical voltage operators
by less than 0.000010 V (0.000067 V on the represented control).
Exact products of the stored coefficients in the four virtual
equations reproduce native work from the induced upper electric
work to within 0.000009 V. Neither check is an independent test of
the continuum dynamics.

The three reproducible stages are ``periodic_current_work.py``
(disjoint shells), ``periodic_current_solve.py`` (assemble both
components, then ``switch``), and ``periodic_current_observation.py``
(seven physical observation groups, then ``compare``). Their
``periodic-current-{P,T,switch,independent-circuits}-20261125``
packets contain the signed operators or rates and input hashes.
Poloidal source loads are added **before** the radial field solve;
adding the energies of the radial parts would omit mutual work.

To reproduce the quadrature correction, run
``periodic_radial_reconstruction.py`` with ``--source chebyshev
--radial 160 --work-longitudes 176``. Pass that packet as
``--inherited-source`` when assembling the poloidal parts. For the
toroidal parts use ``--radial-rule 96 8`` and assemble all shells.
Pass the two completed work packets to ``switch --poloidal …
--toroidal …`` and the resulting rates to ``compare --switch …``.
The ``periodic-joint-reassembly-check-20261125`` packet retains
the signed independent measurements on all four re-solves; the
``periodic-mapped-source-radial-panels-20261125`` packet retains the
signed interval integrals. Neither requires fitting a voltage.
The three ``periodic-mapped-source-angle{12,24,48}-20261125``
packets contain the direct integration on both saved rates.
The figures are generated by ``plot_periodic_current_validation.py``.

For the crossed apex/longitude study, use ``--refine-ends --order 64``
for both work components. Use ``--degree 96 --longitudes 288`` for
poloidal loads and ``--radial-rule 96 8 --shell-rule 48 64 288 10``
for toroidal work. Each can be divided with ``--part 0`` through
``--part 3`` and ``--parts 4``: all four parts are needed for each
assembly. Generate the inherited source on the same knots with
``--refine-ends --degree 96 --work-longitudes 288 --radial 160``;
repeat at 240 to check the source quadrature independently. Supply
the assembled components to ``switch`` once: it re-solves each of
the four current spaces and their common base at five field degrees.
Use ``current-balance`` on those rates to check returned current,
and ``nested-work`` to check magnetic work between trial spaces.
Neither is a substitute for an independent voltage measurement.

For those voltages, run the observation groups with the same apex
knots and longitude order; ``compare`` reads the new switch rates.
The additional ``poloidal-tail`` and ``toroidal-tail`` measurements
are grouped by path: 0--2, 3--5, 7--9 and 10--13 (6 repeats 7).
For the four new locations the measurement includes degrees 1--144
as well as the two higher bands. ``tail-check`` combines the
*signed* component increments at 144, 176 and 208 before taking
voltage norms. The current-space cutoff (order in apex longitude),
field degree in the solve, and geographic degree of the observer
are three different controls.

For the closed-circuit audit, ``periodic_footprint_work.py poloidal``
reads the original disjoint radial-load parts plus the corrected
mapped sources. Its ``toroidal`` command takes one source-assembly
part containing the shared shell nodes; repeat with
``--split-test-edges`` for the independent radial control. Pass the
two native work packets to ``compare`` and use
``--refinement GEOGRAPHIC SPLIT_TOROIDAL`` for the two independent
measurements. Save the signed drive operators and physical drive
Gram together: if :math:`G=LL^T`, the maximum voltage of a row
:math:`v` is :math:`\|vL^{-T}\|_2`, at the stated 0.15 mV/m
surface-RMS upper step.

Localized field-aligned currents
--------------------------------

At an upper electric step with zero surface curl the magnetic field is
continuous. Neither boundary's normal-field *rate increment* is driven
at that instant, but the currents can respond. This lets us test the
current part of Faraday independently of a time integrator. The lower
boundary has not been switched off and the normal field is not held
fixed in the time-dependent model.

Use compact patches in field-line labels (apex angle and geographic apex
longitude). A signed current element :math:`dI` is carried unchanged from
the upper sphere to the ionosphere. On a sphere its Poisson load is
:math:`\int v\,dI` for scalar test :math:`v`. For its horizontal magnetic
field the volume source uses the actual tangent :math:`(d\mathbf x/dr)dI`
of the curved IGRF line, not a radial wire. In local coordinates
:math:`x,y\in[-1,1]` the flux density is proportional to
:math:`(1-x^2)^3(1-y^2)^3` times a polynomial. The two odd linear shapes
are neutral bipoles. Including a constant shape allows transfers between
patches with **one** global neutrality condition; including the three
quadratics allows the current profile to curve within a patch. No
coefficient was selected by fitting an observed voltage. Volume FACs,
closed returns and separating sheets of the parent trial are retained.

The first experiment covers :math:`0<a<\pi/8` on both legs, with up to
16 equally spaced longitudes. The subsequent spatial control extends
these currents across the caps using overlapping bands. Self, mutual,
and separating-sheet magnetic work use one positive field construction
per magnetic component. A second observer reconstructs the flux using
a radial Green function and spherical-harmonic Poisson fields. It
evaluates both terms of Faraday on eight known circuits with 500 km
upper footprints **and sixteen new circuits**, eight inside and eight
outside the original annulus. All twenty-four are excluded from the
evolving current coordinates. The new circuit pairs span nominal
1,200 km at the upper boundary; their lower footprints follow IGRF.

For an additional drive-independent test, let :math:`h_i` be the magnetic
work of the held-out circuit with every trial field and :math:`H_{ii}`
its self work. Its unrepresented energy fraction is
:math:`1-h_i^T H^{-1}h_i/H_{ii}`, where :math:`H` is the energy of
the independent trial currents. This measures distance to the trial
space, not the voltage error for any specific drive. The reported
squared norm of the magnetic **rate** is likewise not a time-dependent
magnetic-energy budget.

**What the first band explains.** The original smooth trial had 245
independent currents; one annulus adds 191 while preserving all 245.
For each circuit we measure the signed sum of the applied endpoint
voltage and the magnetic flux rate through the loop: it should be zero.
On the original eight circuits the RMS for the two example drives falls
from 53.23/63.86 V to **2.15/1.87 V**. With the same local curvatures
but no transfers between patches it is 7.06/6.42 V. The sixteen new
circuits distinguish a local improvement from a global one: the eight
inside the band improve from 29.66/41.44 to 2.88/3.88 V, whereas
the eight outside still miss by **53.22/36.19 V**.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/localized-cap-annular-results-20261125.png
   :alt: Increasing the range of current profiles in the first band closes most of the voltage on the original circuits, but large signed errors persist outside that band.

   P: two local bipolar profiles, T: also permit current exchange
   between patches, Q: also permit quadratic curvature in each patch.
   The counts 4, 8 and 16 are patch centres in apex longitude on each
   leg, not IGRF degrees. Panel B maximizes over all linear combinations
   of 81 prescribed voltage shapes at 0.15 mV/m upper-surface RMS;
   it is an absolute voltage, not a percentage of a vanishing drive.
   Panel C retains all 24 signed errors for both example voltages.

On the annular trial, changing the source-integration order from 14
to 22 with the magnetic field resolution fixed changes no group's
two signed-voltage vectors by more than 0.00028 V RMS. Changing the
magnetic field resolution at source order 22 changes them by up to
0.61 V. Independently changing the flux observation from angular
degree 112 to 144 changes them by up to 0.75 V. These are measured
changes, not certified truncation-error bounds. None explains the
large residual outside the first band.

**Whole-cap control and integration repair.** Add three overlapping
bands on each upper-connected leg, giving 676 independent currents.
The physical coverage changes without changing either boundary law
or fitting any circuit. The old toroidal and poloidal energy blocks,
including their mutuals with the eight withheld tests, are preserved
to relative norm differences below :math:`2\times10^{-16}` at the same
integration rule. On independent samples along the whole cap, the
maximum sine of the angle between the transported current and IGRF is
:math:`3.9\times10^{-7}`; the largest relative RMS change of transported
background magnetic flux is :math:`5.2\times10^{-8}`.

There was an identifiable integration defect on the wider current
patches. The native toroidal source is the integral of a meridional
spline times a longitude Fourier mode against the conserved flux.
A single quadrature rule across the entire patch can miss both the
spline breaks and the oscillations. Split the meridian at the actual
spline knots. In longitude the current profile is a polynomial of
degree at most eight; integrate its finite Legendre expansion using
:math:`\int_{-1}^1 P_n(y)e^{ity}dy=2i^n j_n(t)`. There is no extra
current coordinate or smoothing. At three radii, changing the
meridian rule from 14 to 22 nodes per span changes the two example
toroidal fields by less than :math:`10^{-15}` in the shell energy norm.
The old 22-point source rule differs by 0.91--1.26% on the same fields.

For the poloidal field we still integrate along actual traced currents.
The independent degree-48 horizontal-current check on those same
three spheres changes by 7.1--16.8% between source orders 22 and 64;
orders 48 and 64 agree to better than :math:`10^{-9}`. These are
the two fixed **local** current combinations, not error bounds for
all currents. To attribute changes after a re-solve, use the exact
finite-difference identity for :math:`(H_P+H_T)r=-e`:

.. math::

   H_2(r_2-r_1)=-\Delta e-\Delta H_P\,r_1-\Delta H_T\,r_1 .

Each term is solved with the *same* second field matrix and measured
on the *same* independent circuits. Add signed voltages, not their RMS
magnitudes. This checks how the two computed solutions differ; the
separate electric circulation plus flux rate is the test of physics.

.. csv-table:: Repaired switch at fixed physical footprints. All entries are volts RMS over eight circuits; pairs denote the two prescribed example drives.
   :header: "Circuits", "Applied", "First band only", "Whole cap, coarse", "Whole cap, fine", "Worst of 81, fine"

   "Original eight", "57.57 / 70.17", "2.15 / 1.86", "1.96 / 1.54", "1.66 / 1.29", "14.17"
   "New, inside first band", "32.03 / 29.87", "2.88 / 3.87", "1.64 / 1.92", "1.40 / 1.86", "21.60"
   "New, outside first band", "159.18 / 143.42", "53.22 / 36.19", "3.14 / 5.57", "3.22 / 5.63", "33.19"

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/localized-cap-repaired-Faraday-and-work-20261125.png
   :alt: Extending the current cover reduces the worst outside-band error from 315 V to 33 V. It persists on both corrected magnetic resolutions. Individual circuit errors for the two example drives have both signs.

   Each point in A is a separate solve. Numbers below the axis are
   physical current counts. Coarse and fine use the same 676 currents
   but different magnetic field resolutions. The circuits are measured
   by the same degree-144 flux observer at source order 80. B retains
   the signs on both upper-connected legs for two example drives;
   neither example is the worst case in A.

The repaired coarse/fine changes of the two signed voltage vectors on
the farther eight are **0.35/0.49 V RMS**. On the fine solution, changing
observer degree 112 to 144 at fixed source integration gives 0.061/0.079 V;
changing source order 64 to 80 at degree 144 gives 0.028/0.026 V.
Before repairing the source integrations, the worst finer-field error
here was 104.40 V. Refining the field without resolving its source
could give a misleading *increase* in error.

**What is still wrong on a resolved scale?** Hold the worst drive of
the repaired fine solution fixed. It applies 117.05 V RMS on the
farther eight. The coarse and fine imbalances are 32.93 and 33.19 V;
the signed change is 0.49 V RMS. The two observation controls change
that same vector by 0.11 and 0.09 V. The mismatch has both signs and
occurs on both IGRF legs; 84% of its squared voltage lies on circuits
oriented along the apex-angle coordinate. This is not uniform
convergence, nor an effect confined to a point on the separator.

The last trial enlargement (580 to 676 currents) added all 96
currents **inside the first band**. It added none in the band containing
the farther eight circuits. Their worst imbalance changed only from
33.90 to 33.19 V. Varying the representation *there*, in both apex
angle and longitude, is the next discriminating test; this plateau
cannot be used as convergence evidence for a locally unchanged trial.
Do not use it to infer a new boundary law. A new coupled equilibrium
and the independent boundary, current, ribbon and energy checks on
its time history are still required after this switch test passes.

Resolving the current in the band actually being tested
-------------------------------------------------------

The 33.19 V result above is the baseline for a controlled experiment,
not a fundamental error floor. Keep all 676 currents. On the two
IGRF legs in the next band, keep the same eight patch locations and
the same flux envelope. Inside each patch expand in
:math:`J_i(x)J_j(y)`, where :math:`J_p=P_p^{(3,3)}/P_p^{(3,3)}(1)`
is orthogonal in the existing compact weight :math:`(1-x^2)^3`.
Here :math:`x` is apex angle and :math:`y` is apex longitude.
The two degrees can now be varied independently. All added shapes
are charge-neutral; the previous interpatch transfers and sheet
currents still evolve. Re-solve all 81 applied gradients on each of
the sixteen rectangular spaces. The largest has 1,156 independent
currents. None of the forty finite observing circuits is a trial
current. Sixteen circuits were placed before these solves, half in
the target band and half farther poleward.

**An independent check of the electric term.** The switched field
is :math:`+\nabla_S\Phi`, with :math:`\Phi=B_{0r}^2Y` for each drive
harmonic :math:`Y`. Integrate the tangential vector along the actual
upper arcs, from end 1 to end 0, before averaging over the translated
500 km footprints. Its circulation must equal
:math:`\langle\Phi_0-\Phi_1\rangle`. These two computations agree to
less than :math:`6\times10^{-12}` V RMS on every group of eight circuits
for the complete unit-drive space at the finest rule. This checks
the sign and scale of the applied voltage, independently of induction.

The experiment distinguishes **two magnetic errors**. The original
eight circuits have virtual test fields in the solve's magnetic
discretization; their equations were never enforced. Evaluate those
rows and also measure the *same* circuits by an independent harmonic
Green/Poisson reconstruction. With the largest current trial and
source order 48, on the coarse field's worst original drive the two
residuals are 3.69 V and 33.01 V RMS, and their signed vectors differ
by 30.23 V RMS. On the finer field's own worst original drive they
are 20.86 V and 21.43 V; their difference is only 0.75 V. Each
comparison holds its drive and rate fixed. The coarser field misses
flux; the finer field exposes a residual in an omitted current
equation even in its own representation. Refining the flux observer
alone cannot enforce that equation. Individual circuit errors need
not decrease monotonically with Galerkin enrichment.

For a quantitative check, let :math:`C` be the eight virtual fields
and :math:`X` the solved trial. Their remaining energy Gram matrix
is :math:`S=H_{CC}-H_{CX}H_{XX}^{-1}H_{XC}`. If
:math:`\rho=e_C+H_{CX}r_X`, any rate correction that preserves the
solved equations and satisfies these omitted equations must have
squared norm at least :math:`\rho^T S^{-1}\rho` in this magnetic
discretization. On the fine field's worst original drive this implies
a missing rate norm of at least **2.0%** of the retained rate norm.
This uses no fitted circuit in a solve, and does not bound a
time-dependent magnetic energy or the continuum discretization error.

.. csv-table:: Maximum RMS Faraday defect over all 81 unit drives. Each row contains eight finite circuits; volts refer to the same 0.15 mV/m applied-field RMS. The denominator is the largest applied RMS *on that group*, not the voltage on the worst-defect drive.
   :header: "Circuits", "676 currents (V)", "1,156 currents (V)", "Max. applied (V)", "Defect / max. applied"

   "Original", "14.17", "21.43", "448.72", "4.78%"
   "First band", "21.60", "20.46", "479.41", "4.27%"
   "Target band", "33.19", "3.24", "493.40", "0.66%"
   "New in target", "51.94", "2.73", "482.78", "0.56%"
   "New beyond target", "17.81", "11.83", "506.76", "2.33%"

For the **same** previously worst target-band drive, the applied
voltage is 117.05 V and the remaining imbalance is 1.38 V, or
1.18%. Looking only at the best example would miss the first row:
enriching a different band worsens the original group. Across all
five groups, increasing source integration from order 48 to 64 at
fixed fine magnetic resolution changes the signed voltage operator
by less than :math:`8\times10^{-6}` V RMS. This is not convergence
of the current space, or a bound on the magnetic-field truncation.

The independent **flux observation** has its own uncertainty. Changing
its Green/Poisson rule (degree 112 to 144, with the corresponding
shell and footprint rules) at fixed local source integration changes
the voltage operator by 4.38, 2.88, 0.91, 1.09 and 0.57 V RMS in
table order. At fixed degree 144, changing the observation's local
source order from 64 to 80 gives 0.053, 0.027, 0.888, 0.942 and
0.003 V. The changes are signed operators; their norms do not add
and varying both at once can conceal cancellation. These differences
are refinement controls, not rigorous upper error bounds.

Finally, hold the solved rate fixed and refine **only its toroidal
flux measurement**. On the same 118 spheres, solve the surface
Poisson problem for each physical observing current, then pair the
potential with all the volume FACs and sheets by reciprocity. At
the solve's field rule this recovers the eight archived virtual
rows to :math:`1.3\times10^{-15}` relative. Increasing the meridional
intervals from 36 to 48 and the longitude order from 40 to 48,
with corresponding surface quadrature, changes the maximum measured
voltage by 0.14, 0.19, 0.22, 0.23 and 0.12 V RMS, respectively.
This is a fixed-rate flux check, not a re-solve with a different
magnetic energy. It makes another toroidal *observation* refinement
alone a poor explanation for the residuals of 12--21 V.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/cap-band1-tensor5-physical-comparison-20261125.png
   :alt: The worst voltage decreases in the refined band but not on all circuit groups. A separate table varies longitude and apex-angle degrees on the identical previously failing drive.

   Left: all 81 drives, solving separately at each local tensor degree.
   Right: the same drive in every cell; its upper electric arc and
   observing footprints never change. In particular, apex/longitude
   degrees (2, 3) give 2.96 V, whereas (3, 2) give 16.99 V.
   A meridionally oriented failing circuit does not by itself identify
   missing meridional structure in the current.

**A specific next trial, not an inferred boundary condition.** The
first-band flux envelope vanishes cubically at its two edges. At the
outer grazing circle :math:`a=0` the magnetic flux measure on these
traced IGRF charts is instead
:math:`d\Psi=\mathbf B_0\cdot(\mathbf X_a\times\mathbf X_v)\,da\,dv
=O(a)\,da\,dv`. Doubling :math:`a` from 0.005 to 0.010 radians
gives a log slope of 0.9999 on both legs (48 longitudes). Since
:math:`dI=\alpha\,d\Psi`, the compact enrichments can only change
:math:`\alpha` by :math:`O(a^2)` there; the inherited regular and
sheet coordinates are untouched. A general bounded FAC need not have
that quadratic zero. Test a current space defined in bounded
:math:`\alpha` against the same held-out finite voltages, retaining
the existing sheets, and distribute the refinement beyond the target
band. The matched experiment below separates this restriction from
the effect of simply increasing the number of current coordinates.

This need not introduce a large new basis. With :math:`s=8a/\pi` inside
the first band, compare :math:`s^3(1-s)^3\mathcal P_p` with the space
of the same maximum polynomial degree that allows bounded current at
grazing, :math:`s(1-s)^3\mathcal P_{p+2}`. The latter adds exactly
two meridional shapes per longitude profile:

.. math::

   s(1-s)^3\mathcal P_{p+2}
   =s^3(1-s)^3\mathcal P_p
     \;\oplus\;\operatorname{span}\{s(1-s)^3,\ s^2(1-s)^3\}.

This follows by factoring :math:`s^2` from a polynomial after
subtracting its constant and linear Taylor terms. It isolates the
missing traces from ordinary interior resolution. The global
neutrality constraint still applies; do not impose a separate
condition on each cap or identify a separating-sheet current with
one of these bounded volume-current modes.

**Matched test of the two missing traces.** With the identical 1,156
parent currents, add 192 profiles spanning the previously missing
value and slope of bounded :math:`\alpha` at grazing. As a control,
instead add 192 interior profiles at exactly the same sites and
longitude degrees, preserving the cubic endpoint zero. No measured
voltage enters either space. On the original group's previously
worst drive, the degree-72 poloidal / refined toroidal solve gives
**21.00 V** on the parent, **1.13 V** with the two traces and
**15.49 V** with the equal-size interior control. With all additions
it gives **0.97 V** on that same drive. All four voltages use the
same independent degree-176 observer and the same 500 km footprints.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/cap-trace-faraday-and-current-20261125.png
   :alt: Five groups of held-out circuits comparing the parent, trace, interior and full trials, for all normalized drives and for the same prior worst drives.

   A: maximum Faraday defect divided by maximum applied voltage in
   each group. B: RMS volts on the *same* previously worst drive per
   group. Neither the eight original circuits nor the 32 additional
   ones are equations in the solve.

.. csv-table:: Finest switch: 1,940 independent currents, 81 smooth unit drives, eight held-out circuits per row.
   :header: "Upper-connected circuits", "Maximum applied (V RMS)", "Maximum defect (V RMS)", "Ratio (%)"

   "Original",448.72,2.545,0.567
   "First band",479.41,2.457,0.513
   "Target band",493.40,0.605,0.123
   "New in target",482.78,0.546,0.113
   "New beyond",506.76,1.194,0.236

Both maxima in each row are over the same physically normalized
drive space, but need not be attained on the same drive. This is
not a pointwise relative bound for a nearly unforced circuit. The
largest change in a group's signed voltages on refining the flux
observer from 144 to 176 is 1.48 V RMS; re-solving the poloidal
field from 60 to 72 changes them by at most 0.23 V RMS. Across all
81 drives, the maximum relative change in the magnetic rate in the
degree-72 energy norm on that last re-solve is 0.056%. That norm
is not a time-dependent energy balance.

The unenforced original-eight work equations and an independently
reconstructed flux do not measure exactly the same discrete field.
At degree 72, decomposing their **signed** difference with the
geographic degree-144 observer gives 3.28 V RMS from changing the
toroidal reconstruction, 0.069 V from the matched-degree poloidal
calculation, and 0.312 V from including poloidal degrees 73--144.
The electric arcs agree to below a nanovolt. These are separate
operator norms; their magnitudes do not add. This identifies the
dominant difference between two measurements, not a correction to
apply to either one.

The five separate closed circuits have zero applied voltage: their
two ionospheric arcs have no electric increment and the legs are
ideal. One circuit is represented and is only a control. On the
other four the maximum RMS total flux rate is **3.425, 3.450,
3.506 V** on the degree-48, 60 and 72 re-solves. Individual closed
FACs can respond, but the *total* flux through each closed circuit
should not change at this switch. The nonzero residual cannot be
normalized by zero applied voltage. For scale, the native poloidal
and toroidal maxima on the held four are 27.58 and 28.10 V RMS;
their signed sum has the 3.51 V maximum. The represented control's
maximum residual is 4.2 microvolts. On the held four, changing
only the sampled poloidal perimeter from 20 radial / 24 arc nodes
to 36 / 40 can change the RMS by at most 1.38 V on this field.
This follows from the dual norm of the difference of the two
perimeter functionals and the actual magnetic-rate energy in each
harmonic band. It is an upper bound on that change of rule, not a
bound on error to the continuum.

**Is this just the voltage observer, or is a current equation missing
from the trial?** Build the magnetic work of each test FAC from its
transported volume current, at the radial nodes of the degree-72
energy. Its toroidal work is the same shell-Poisson pairing as the
native loop measurement. For the poloidal part, bound the difference
between the independent perimeter and this current load in the dual
energy norm. On the four withheld loops the difference is at most
**0.1782 V RMS**; the integrated poloidal self-work of the represented
control reproduces its stored value to :math:`2\times10^{-15}`
relative. The reverse triangle inequality therefore leaves **at least
3.328 V RMS** in the withheld current equations on this discretization.
Independent degree-72 Green reconstruction of the poloidal flux
changes the four-loop voltage operator by 0.088 V RMS. With both
magnetic components reconstructed independently, the defect is
3.70 V RMS at degree 72 and 3.64 V with the toroidal observation
raised to degree 144. The represented control has a 0.60 V residual
on the latter observer, compared with 4.2 microvolts in the native
work form: the distinction between measurement and representation
matters even for a circuit present in the trial.
This is evidence of a limitation of the **represented closed-current
space**, not a contradiction of continuum Faraday. It does not prove
that adding any particular family of currents will fix it.

**Which closed currents?** Keep the 1,940-current parent, the
boundary laws, the 81 drives and the observing paths unchanged.
Extend the smooth global meridional return from apex/longitude
orders (3,3) to (5,5), independently and together. Recompute its
magnetic self-work and every mutual, including separating sheets;
three existing source columns reproduce the old poloidal and
toroidal mutuals to relative errors of
:math:`1.1\times10^{-14}` and :math:`4.4\times10^{-16}`.
The full tensor has 1,978 independent currents. No loop voltage
enters this solve.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/closed-global-5x5-faraday-comparison-20261125.png
   :alt: The four closed-loop voltage errors rise for the full tensor on all three observers, whereas the five upper-connected groups stay below one percent.

   Left: maximum over the same unit drives of the RMS voltage on
   four withheld closed loops; zero is the exact switch condition.
   Independent 72 and 144 reconstruct *both* flux components at the
   stated geographic degree on each solved rate. Right: the five
   groups of eight upper-connected circuits with the degree-176
   flux observer. The diamond is the worst group. The dotted 1%
   line applies only to groups with nonzero applied-voltage scale.

On the finest independent observer the closed defect changes from
3.669 V on the parent to 3.361 V (apex only), 3.965 V (longitude
only), 5.359 V (both sets, without their products) and **5.064 V**
(full tensor). The degree-72 observer gives 3.703 and 5.138 V
on the parent and full tensor. Agreement of these *maxima* is not
an uncertainty bound on individual drives: changing observers
can change the signed four-loop operator by 1.73 V RMS. For the
*change produced by the new currents* the observers agree much
more closely: 4.486 versus 4.491 V RMS, with a signed-operator
difference of 0.226 V RMS.

Keeping the **physical drive fixed** distinguishes a misleading
improvement from convergence. On the original worst drive the
defect falls from 3.669 to 2.392 V. On the full tensor's worst
drive it rises from 2.373 to 5.064 V. The largest change on the
latter drive is on the loop at apex radius 1.35 and apex longitude
4.6 radians: its signed flux rate changes from -2.09 to -9.74 V
in the saved drive orientation. Both loops near longitude 0.7
also have nonzero errors; a single outlying sample is not the
whole problem.

This need not contradict the positive magnetic energy. With the same
forcing and nested trial spaces, the change in rate
:math:`\delta r` satisfies :math:`H(v,\delta r)=0` for every old
test current :math:`v`. The change in the residual of a *withheld*
current :math:`y` is :math:`H(y,\delta r)`, which can have either
sign. The finite solve verifies the corresponding work identity to
better than :math:`7\times10^{-12}` relative to the parent applied
work. This checks the solve, not any withheld voltage.
Using the saved orthogonal rate-energy increment and
:math:`-r_{\rm parent}^{T}e` as the reference Gram matrix, the
largest relative change in the magnetic rate's energy norm is
2.70% over the 81-dimensional drive space (2.39% on the new worst
closed-loop drive). A small change in this global norm need not
give a small voltage change on an individual circuit.

The four closed footprints are **not** 500 km. On the two 250 km
loops the degree-144 maximum rises from 4.31 to 7.05 V RMS; on the
two 100 km loops it rises from 3.59 to 4.47 V RMS. These are widths
at the first ionospheric footprint, verified using the traced surface
metric. The closed failure is not confined to the narrowest
measurements. Conversely, this is not a closed-loop failure measured
at 500 km. For orientation, the shortest degree-72 poloidal harmonic
has a nominal half-wavelength of 282 km at the lower sphere; this
is not a resolution bound for the separate toroidal representation.

**Does widening the closed loops remove the problem?** Hold apex
radius (1.35), longitude, arc span, drive and solved rates fixed.
Double the footprint width at the first ionosphere; the full 500 km
support fits on closed lines at both selected longitudes. These are
ionospheric widths; the upper-connected widths above refer to the
upper sphere. Both wide observations are absent from every solve.

.. csv-table:: Maximum absolute volts on each closed loop over unit drives. Independent geographic flux, degree 144 for both magnetic components.
   :header: "Apex longitude (rad)", "Footprint FWHM (km)", "1,940 currents", "1,978 currents"

   0.7,250,1.130,0.625
   0.7,500,0.382,0.384
   4.6,250,5.698,9.881
   4.6,500,4.794,7.847

The 250 km loop at 0.7 is the one represented control, not a
withheld pass. Re-evaluating both 250 km paths reproduces the
original signed operators within :math:`1.1\times10^{-5}` V per
loop for every trial and unit drive. At the failing 500 km loop the
degree-72 to 144 change of the signed operator is below **0.082 V**
on either the parent or full solve. On the previously fixed tensor
worst drive its signed voltage goes from **-1.34 to -7.77 V**.
For the pair of 500 km loops the independent maximum RMS is **3.39
to 5.55 V**. This is a failure of closure on these resolved circuits,
not a claim about all longitudes or an estimate from point fields at
the separator. Changing the observer alone is not a continuum
refinement of the solved field.

The refinement leaves a precise restriction unchanged. Its new FACs
are :math:`f=\partial_u I`, with :math:`I=0` at both apex limits.
Hence :math:`\int f(u,v)\,du=0` at *each* longitude :math:`v`.
Re-solving can change the amplitudes of the **old** currents with
nonzero apex-integrated flux; the 38 additions cannot add any
new longitude pattern for that quantity. In contrast, a withheld
finite ribbon has two separated field-line ends and a nonzero
signed apex integral. In an ordinary periodic Fourier expansion,
82--93% of the squared longitude norm of its signed end density
lies **above** order 16 on these four loops. This describes the
test *source*, not the error of its smoother magnetic field or
the fraction of voltage the trial must miss. The existing trial
also has non-Fourier currents. The signed magnetic work below
tests whether that marginal actually dominates the discrepancy.

Before selecting another current family, split each remote test FAC
itself. In apex radius :math:`u` and longitude :math:`v` its
transported density is :math:`\rho(u)G'(v)`, with
:math:`\int\rho\,du=1`. If :math:`w(u)` is the model's existing
unit-integral longitude-return profile, then

.. math::

   \rho(u)G'(v) = w(u)G'(v) + [\rho(u)-w(u)]G'(v).

The first current carries the entire apex integral; the second
redistributes it in radius. Each is conserved on the actual curved
IGRF lines. Their separate work depends on the specified profile
:math:`w`; their sum does not. At this switch the electric increment
on both return arcs and the normal-field rate on the lower sphere
are zero. Thus the divergence-free part of a lower return does no
incremental work. That simplification does not apply to a general
time-dependent state.

.. csv-table:: Change on the tensor's worst physical drive, at the same apex longitude (4.6 radians). Signed volts; the two middle changes add to the last.
   :header: "Footprint", "Parent total", "1,978-current total", "Apex-integral change", "Redistribution change", "Total change"

   "100 km",-3.213,-2.132,-1.081,+2.162,+1.081
   "250 km",-2.131,-9.801,-1.044,-6.626,-7.670

The virtual currents use both magnetic components of the updated
rates. The actual test FAC independently reproduces the native
physical perimeter to within **0.00014 V** on either loop, maximized
over all five trial spaces and all unit drives. Refining the test
FAC's poloidal source integration changes the separate work terms
by less than **0.00040 V**. These are calibration and integration
checks on the discrete field, not continuum uncertainty.

Thus **86%** of the worsening on the 250 km loop on this same drive
is work on a current with **zero apex integral**. On the 100 km
loop that same part changes in the opposite direction.
The missing work is therefore not predominantly work on the
apex-integrated test. This is an exact split of the *test current*,
not an energy-orthogonal split of the *solution*. Adding a marginal
mode can still change the other work indirectly. Longitude dependence
matters in both parts: the missing freedom can be how the current
redistributes between apex heights *at each longitude*.
The next trial should give that redistribution local support in both
coordinates around the entire closed region, with a matched pure
longitude-transfer control and withheld finite paths. No retuning
of the upper impedance follows from this experiment.

The added currents did have overlap with the failing test. For a test
whose magnetic work columns are :math:`h_o,h_n`, the energy of its
projection onto the parent is :math:`c_o=h_o^T H^{-1} h_o`. With
old/new mutual work :math:`B` and new self-work :math:`K`, the
increase is

.. math::

   \Delta c = z^T(K-B^T H^{-1} B)^{-1}z,
   \qquad z=h_n-B^T H^{-1}h_o .

On the remote 250 km loop this increases the **previously captured**
test energy by 33.5% for redistribution and 0.22% for the apex
integral. These are not percentages of the unknown total continuum
energy. Improving this projection is real, but it does not imply
that its signed voltage for an independently specified drive improves.

An older 0.5 s history had a larger contribution from the
apex-integrated test. It had a different drive and trial space,
and nonzero electric and normal-field increments. Its measured
work is **not** reused here. Only the two time-independent
test-current densities and their traced geometry are shared.

An independent limit check does not require a magnetic time step.
Pull a smooth prescribed upper voltage :math:`\Phi=B_{0r}^2Y_i`
back to both ionospheric caps along the traced lines and set the
closed-tube voltage to zero. This potential is continuous at the
separating footprint. Integrating its surface gradients against the
boundary currents on **both actual spheres**, including the
separating sheets, gives opposite work. Relative to the applied
work operator, their sum falls from **0.00470% to 0.00197%** on
refining the boundary quadrature and surface space. This tests
ideality, signs and electric mapping for a manufactured steady
potential. It does not impose or test the resistive law of a
coupled steady solution.

**Magnetic field at the two boundaries.** The horizontal poloidal
field uses :math:`s'(r)\nabla_\Omega Y/r`. On the actual degree-72
switch rates, compare its degrees 1--24 with the independent
solid-harmonic continuation of the *same* volume FACs and sheets.
With 28 radial panels the point derivative of the Galerkin spline
differs by **42.6% below and 3.25% above**. The boundary flux from
the radial energy equation differs by **0.00120% and 0.00000116%**
respectively. With 14 panels the latter differences are 0.00608%
and 0.00000753%. These are operator norms of the horizontal
field on each sphere, not pointwise errors at a sheet. Use the
energy-consistent trace, and check its harmonic range when preparing
the steady boundary work. Neither endpoint derivative enters the
zero-normal closed-circuit switch measurement.

**A separate source-integration error, isolated without changing a
single current.** On the saved 1,156-current switch, compare the
radial curl of the joined-shell toroidal magnetic field with the
radial FAC and sheet flux transported across the same sphere. Test
in geographic harmonics through degree 8, over the same 81 upper
drives. The entries are operator norms divided by the resolved
direct-current norm; the independent source integral supplies that
denominator, not the magnetic solve.

.. csv-table:: Radial Ampère check on the parent current rate
   :header: "Radius / reference radius", "Field vs old direct (%)", "Field vs refined direct (%)"

   1.08,1.858,0.000218
   1.30,0.0000538,0.0000538
   1.49,0.0000000156,0.0000000156

Only the meridional integration of the inherited sources changes
from 64 to 96 nodes in the decisive lower-radius comparison;
96 to 128 nodes and 256 to 384 longitudes each change the answer
by less than :math:`5\times10^{-9}` percent there. At the same
fixed physical current and on its worst-error direction, 99.996%
of that lower-sphere correction comes from the **regular closed-line
FAC degrees 49--64**. The separating sheets, logarithmic FAC and
new cap currents do not explain it. On the middle sphere the much
coarser 32-node error is likewise dominated by closed degrees
33--64; 64 nodes already resolve it.

There is a geometry-independent way to reproduce the mechanism.
Writing :math:`z=2\sin^2 a-1` and denoting its value on the turning
line by :math:`z_0`, the manufactured flux moment is

.. math::

   \int_{a_{\min}}^{\pi/2} P_p(2\sin^2 a-1)\sin(2a)\,da
   =\frac{P_{p-1}(z_0)-P_{p+1}(z_0)}{2(2p+1)},\qquad p\ge1.

At radius 1.08 the largest absolute error through degree 64 is
0.0559, 0.00165 and below :math:`3\times10^{-13}` at source
orders 48, 64 and 96. A scalar analytic integral exhibits the error
without IGRF tracing, a magnetic boundary condition, or a time
derivative. This diagnoses the **current measurement**. Its influence
on a Faraday voltage must be measured separately by changing source
integration both in the magnetic work and in the flux observer.

**Currents and the separating sheet.** There are two independent
current tests. First, transport a compact current element as
:math:`(d\mathbf x/dr)dI` along the actual curved line. Compare its
geographic radial and Cartesian moments (degrees 0--4) against
:math:`\alpha\mathbf B_0` evaluated directly from the 2020 IGRF
coefficients. On both boundaries and three gap spheres these tests
agree to better than :math:`8\times10^{-10}` relative on the
degree-72 switch rate. This tests the volume currents, not a line
measure on the interface.

Second, apply Ampère's law on finite patches at radii 1.12, 1.27
and 1.45. Compute the circulation of the toroidal magnetic field
around their edges, and independently integrate the enclosed volume
and sheet current. The poloidal field is a surface gradient and
has no circulation on a closed shell contour. For the **total**
current, use the full right-hand side without any adjustment.
At the finest shell resolution the crossing-group discrepancies on
the degree-72 switch rate are **0.053%, 0.042%, 0.025%** at those
three radii; on the one-sided groups they are **0.355%, 0.286%,
0.091%**.
Doubling the edge quadrature changes the relative comparison by
less than 0.000001%. These are finite-area measurements on 96
contours, not pointwise assertions at the sheet.

There is a subtlety if the sheet is measured *alone*. It need not
carry zero net current on a sphere; its volume return carries the
opposite net current. A spherical Poisson inverse represents only
the mean-free part. With :math:`Q_s` the total sheet current and
:math:`\Omega_D` the oriented solid angle enclosed, the normalized
isolated-sheet identity is
:math:`\oint_{\partial D}\mathbf b_s\cdot d\mathbf l
=I_s(D)-Q_s\Omega_D/(4\pi)`. Comparing against the bare line
instead gave an apparent 1.53--2.83% discrepancy. With the specified
mean, the crossing-group discrepancy is below 0.0073% at the second
shell resolution. No mean is fitted or subtracted from the physical
volume-plus-sheet solution.

Baseline: the smooth upper-boundary switch
------------------------------------------

There is a resolved failure that does not require observing a current
sheet, taking a pointwise derivative or waiting for a long trajectory.
At the instant of a pure-gradient step on the outer sphere the magnetic
state is continuous. The lower electric field is unchanged and the upper
electric increment has zero surface curl. Both boundary **normal-rate
increments** are therefore zero. The gap and sheet current rates can change.
For any admissible smooth test current with upper radial density
:math:`j_{r,t}`, Faraday's law then requires, in the benchmark units,

.. math::

   \int_{\rm gap} \mathbf b_t\cdot\delta\dot{\mathbf b}\,dV
       - \int_{S_M}\Phi\,j_{r,t}\,dS = 0 .

Here :math:`\mathbf b_t` is the magnetic field of the test current with
both normal traces zero. The current-free lower ball contributes zero in
this particular test. Displacement current, wave travel time, temporal
differencing and the width of a sharp ribbon do not enter the equality.
At later times the boundary normal fields remain dynamical.

The toroidal energy had a numerical assembly error. Combining an old
self block with mutual terms integrated on a different grid gave negative
energy for a nearly cancelling pair of physical current distributions.
On each sphere we now apply the same Poisson factor to **all** currents:
if :math:`K=D L L^T D` and :math:`F` contains their source loads, the
shell energy is :math:`W^TW`, :math:`W=L^{-1}D^{-1}F`. The corresponding
ribbon loads use that same factor. On the worst fine-rule direction the
toroidal work changes from :math:`-2.35\,10^{-8}` to
:math:`+6.61\,10^{-8}`; the poloidal contribution is
:math:`+8.46\,10^{-9}` in the same normalization. No current was removed
by a singular-value cutoff and no eigenvalue was shifted.

Positive energy did **not** close Faraday on the 41 added regular cap
currents. The two large-scale applied voltages were 58.70 and 71.40 V RMS
over eight traced upper-connected ribbons. Their electric-plus-magnetic
imbalances were 62.94 and 75.89 V on the fine rule (63.01 and 75.95 V
on the coarse rule). Changing only the poloidal rule changes these RMS
errors by less than 0.01 V.

An independent finite-area check reconstructs the saved current rates
from their transported volume and sheet sources. It integrates magnetic
work in spherical harmonics, without reading the evolution matrix or its
ribbon fluxes. Two smooth test patterns inside the retained regular space
give **0.032% and 0.037%** relative electric-plus-magnetic imbalance.
Two other smooth patterns leave **97.4% and 95.0%**. Each percentage is
the norm over the two drives divided by the norm of the test's electric
work, not a maximum pointwise field error. On the coarser independent
rule the latter figures are 97.4% and 95.0% as well. Thus the discrepancy
is visible across bounded, distributed currents, not just singular
observers. Passing a test that is in the trial does not imply general
Faraday closure.

Those two additional tests were selected from electric potential alone.
Adding them to the trial and re-solving every physical current row
reduces the upper ribbon imbalances to **50.17 and 62.94 V**, but
increases the five closed finite-ribbon imbalances from 2.07 and
3.93 V to 4.69 and 6.77 V.
An alternative that uses no drive in choosing the new currents adds all
longitude orders four and five through meridional degree two on both
caps. The original two withheld smooth tests then miss by **2.07% and
2.48%**, even though the tests themselves were not added. The upper
ribbon imbalances are still 55.34 and 67.07 V. Different observables
need not improve together.

For the balanced longitude/meridional refinement we also found a
second numerical defect: mixing old and independently reconstructed
poloidal blocks can again give negative mutual-energy combinations.
The corresponding fixed-normal field has a simple common construction.
Write :math:`N=\ell(\ell+1)`, :math:`s=r^2 b_r/N` and
:math:`b_{\rm CF}=s'/r`. For each spherical harmonic Ampère gives

.. math::

   -s''+\frac{N}{r^2}s=-rj_{\rm DF},\qquad s(a)=s(R_M)=0.

Integrate this one-dimensional positive Dirichlet form in cubic splines
for **all** sources. Its energy is the angular normalization times
:math:`N\int[(s')^2+Ns^2/r^2]dr`. The perimeter uses the very same
field, :math:`\mathbf A_t=-(s/r)\,\mathbf n\times\nabla_\Omega Y`.
Quadrature is split at current-support edges and uses
:math:`\sqrt{R_M-r}` at the outer end; the currents are still traced
along the IGRF field. This construction concerns the current field
with zero normal-rate increment; it is not a prescription to set the
upper normal field to zero during an evolution.

Not every zero eigenvalue is a quadrature problem. Here nine of the
proposed degree-three cap currents are exactly redundant. In each of
two caps and five real longitude phases (orders 0, 1 and 2) the old
smooth envelopes span :math:`q^2(1-q)^2\mathcal P_2(q)`. The new
envelopes span :math:`q\mathcal P_3(q)`, where :math:`q=2a/\pi`.
After factoring out the common polar factor, their intersection in
one channel is exactly the quartic :math:`q^2(1-q)^2`. Ten channels
minus one global net-current constraint leave **nine** duplicate
directions. We use that count, not a tolerance on the magnetic matrix.
All nine currents are reconstructed from the remaining source columns
to a maximum relative coefficient error of :math:`7.7\times10^{-15}`.
The separating sheets and all independent current patterns remain.

Using these independent coordinates, we re-solved all 81 upper-gradient
loads on four nested current spaces with 208, 220, 232 and 245 physical
currents. Each space has its own coarse and fine magnetic solve, not just a
new observation of the same rate. On the finest trial the two formerly
withheld smooth tests improve to 1.10% and 1.37%; two other, degree-four
meridional tests still miss by 14.9% and 27.9%. The dimensionless linear
equation residual is :math:`3.0\times10^{-13}`. A duplicate current written
in the two equivalent coordinates produces identical toroidal and poloidal
work and circuit flux to within :math:`7\times10^{-16}` of the cancelling
terms. The previous mixed poloidal assembly left :math:`1.25\times10^{-5}`
under this same test.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/regular-cap-switch-validation-20261125.png
   :alt: Two smooth held-out current tests fail on the original regular trial; after balanced refinement the 500 km upper ribbon errors still exceed 50 V, whereas the five finite closed circuits have errors of a few volts.

   A: independent magnetic work for tests inside and outside the original
   regular cap space. Each test was selected from one voltage seed (7 or 8)
   and measured over both drives. B and C: re-solved circuit imbalances.
   Here p and m are the meridional polynomial degree and largest
   geographic apex-longitude Fourier order of the **cap current**, not
   the spherical-harmonic degree of IGRF. Each upper footprint has
   nominal 500 km full width at half maximum; the lower footprints follow
   the actual field lines. Open and filled symbols use different integration
   rules. They are not statistical error bars.

For the eight finite upper circuits, changing **only how the same finest
rate is observed** moves the signed voltages by 0.69 and 0.87 V RMS.
Changing **only the magnetic assembly** and re-solving moves them by 0.36
and 0.42 V on the same fine observer. Neither change accounts for 53--64 V.
The five closed circuits on the fine solve miss by 2.07 and 3.42 V; they
have zero applied voltage increment, so a percentage of that increment
would not be meaningful.

There is also a test of the simpler explanation that the *applied voltage*
is merely poorly represented. Project it onto the regular cap radial
current shapes in the ordinary upper-surface :math:`L^2(dS)` inner product;
evaluate its remainder at the same finite footprints. This uses neither
a magnetic operator nor the evolution equations. On the finest cap trial
the unrepresented voltage accounts for 14.94 and 23.14 V RMS. Subtracting
that signed contribution circuit by circuit still leaves 48.62 and
44.17 V RMS in Faraday. This surface projection is a diagnostic, not
the magnetic energy projection or a bound on the gap solution. This
motivated the localized-current experiments above. A longer time
evolution cannot repair a failed instantaneous identity.

What the upper current space can and cannot represent
-----------------------------------------------------

**The present reduced trial is not a general IGRF solver.** This is a
resolved-scale failure of a particular discretization, not a counterexample
to inductive mapping in the continuum. Changing the axis of the upper
drive changes the conclusion one might draw from the original z-axis
benchmark. The three steps start from the same z-driven equilibrium;
the lower forcing, impedance and magnetic geometry do not change.
On one distant 250 km ribbon, 0.5 s after the step, the independently
observed terms in Faraday's law are:

.. csv-table:: Step-induced voltages (V); each row should sum to zero.
   :header: "Rotation axis", "Electric circulation", "Magnetic flux rate", "Sum"

   x, −5.897, +5.370, −0.527
   y, −0.289, −0.571, −0.861
   z, +0.647296, −0.647344, −0.000048

For the eight upper-connected circuits the RMS imbalances at 0.5 s
are 3.87, 4.77 and 0.00414 V respectively. A second time integrator
changes any half-second circuit result by less than 0.006 mV. The three
independent field-energy budgets close to relative norm error below
:math:`3\times10^{-7}` on the finer quadrature. Energy conservation is
not local Faraday closure. On the finer rule imposing both exact
normal rates changes the y-step's distant 100 km switch-on imbalance
from **639.61 to 646.02 mV**. An earlier 0.033 mV change was incorrect:
two pure magnetic potentials had been treated as FACs in this
fixed-normal control. With both normals zero their fields vanish.
They remain valid degrees of freedom in the *unrestricted* evolution.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/rotation-drive-same-trajectory-validation-20261119.png
   :alt: Changing the driving axis breaks ribbon cancellation despite good energy balance. The virtual upper trace is not confined to the grazing line.

   A: the signed terms must cancel. B: maximum over all unit axes of
   the prescribed rigid rotation, not over arbitrary incoming fields;
   the shading spans two magnetic integration rules, not a certified
   error bound. C: the norm of the three interval imbalances divided
   by the norm of the signed work, measured on each trajectory through
   20 s. D: the passive upper norm of each *virtual circuit test* by
   field-line chart angle; this is not the dissipated power of the
   physical solution or a plot against geographic latitude.

There is a way to test the transfer of FAC without using the evolution
matrix. With normalized :math:`\mathbf g=-\mathbf n\times\mathbf b`,
the two upper measurements must satisfy

.. math::

   \int_{S_M}\mathbf g\cdot\nabla_S\Phi\,dS
      =-\int_{S_M}\Phi\, j_r\,dS .

The right side includes the signed separating sheet as a line measure.
The left side uses the native magnetic trace. With
:math:`\mathbf g=\nabla_S C+\mathbf n\times\nabla_S D`, the same
identity tests every scalar harmonic: the signed source moment is
:math:`-\ell(\ell+1)R_M^{-2}\int C Y_{\ell m}\,dS`. Two independent
source calculations use conserved tube flux and the actual IGRF
:math:`\alpha B_r`. Through degree 24, on the three histories and the
two virtual circuit fields, the maximum relative projected discrepancy
on the finer rule is :math:`7.6\times10^{-9}`. Substituting the
transported current into the rotation work changes either remote
switch-on balance by less than 0.00011 mV. This tests the *retained*
currents, not whether there are enough of them.

For the rigid rotations defined by a constant axis :math:`\mathbf a`,
the prescribed tangential field is :math:`k B_r P_t\mathbf a`.
Its surface divergence is
:math:`(k/R_M)(\nabla_\Omega B_r-2B_r\mathbf n)\cdot\mathbf a`;
its radial surface curl is
:math:`(k/R_M)(\mathbf n\times\nabla_\Omega B_r)\cdot\mathbf a`.
The directly driven gradient and rotated-gradient test scalars therefore
stop at degrees 14 and 13, respectively, for degree-13 IGRF. This
bandwidth statement does **not** apply to the magnetic response, the
impedance, or the induced electric field.

A smooth drive the old trial cannot receive
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Only 62 retained current patterns can do work against an upper gradient
drive. Closed FACs and free magnetic potentials do no such work.
Consider the 81 smooth voltages :math:`\Phi=B_r^2Y_{\ell m}` through
seed degree eight, **including the constant seed**. No nonzero combination
is a constant voltage: they all vanish at grazing. The electric drive
:math:`\nabla_S\Phi` vanishes at least linearly in :math:`B_r`, so it
admits a bounded ideal normal extension. These 81 admissible gradients
have at least 19 combinations invisible to the 62 current tests,
independently of time integration or magnetic quadrature.

We selected the smoothest of these guaranteed missing combinations by
its angular gradient spectrum, without using a ribbon voltage. At an
applied RMS field of 0.15 mV/m, 99% of its gradient power is at degree
10 or below. Direct endpoint differences and electric line integrals
agree to within :math:`6\times10^{-13}` V. On eight upper-connected
ribbons the imposed voltage is **71.4 V RMS**; the coupled re-solve
produces less than :math:`7\times10^{-10}` V of magnetic flux rate on
any of the twenty circuits, through 20 s. Repeating the selection
in the nested 64-voltage space gives 58.7 V RMS. These are manufactured
drives, not errors in a MAGE run. The identified 19 directions contain only about
0.0012–0.0014% of the original rotations' squared electric amplitude.
Their existence proves a source-space defect; it does **not** by
itself explain the tilted rotations' closed-circuit errors.

The first repair needs neither a sheet regularization nor new physics.
On each upper-connected leg choose the ordinary bounded FAC
:math:`\alpha=q\cos^k(a)Q_p(q)V_m(v)`, with :math:`q=2a/\pi` for this
chart. The same labels apply at the topside ionosphere and in the gap.
These profiles vanish at the separating line. One global constraint
balances the two caps; imposing zero net on each separately would
discard a physical current. Multiplication by :math:`q` is exactly the
existing three-term polynomial recurrence. Nineteen additional regular
patterns restore algebraic coupling to the 81 voltage tests; the
41-pattern degree-two, longitude-order-three space improves the weakest
row-normalized coupling from :math:`2.1\times10^{-9}` to
:math:`1.9\times10^{-5}` (endpoint control :math:`3.6\times10^{-10}`).
This is **source coverage, not convergence**. The switch-on results
above include their magnetic energy and all mutual terms; they do not
yet provide a new freely evolving trajectory. Do not count the original
trajectory's energy result as that validation.

The first magnetic test is independent of the evolution. On three interior
spheres (:math:`r/R_E=1.08, 1.30, 1.49`), the regional Poisson calculation
gives the toroidal energy, its mutual terms with the 173 parent source
columns, and the flux through the observing ribbons. The Cartesian
field-energy and current-work matrices for the 41 added currents agree
to relative Frobenius error below :math:`2\times10^{-10}`. The relative
change in their mutual block with the parent currents is below
:math:`1.7\times10^{-7}` between the two shell rules.

A separate calculation projects the transported Cartesian current onto
the radial direction and solves the spherical Poisson equation in Schmidt
harmonics: :math:`\psi_{\ell m}=r^2 j_{r,\ell m}/[\ell(\ell+1)]`.
The largest fractional energy difference over **all linear combinations**
of the new currents, taking the worst of the three spheres, falls from
10.1% at degree 16 to 0.374% at degree 32 and 0.0155% at degree 64.
Increasing the source quadrature from 40 angles and 160 longitudes to
80 and 288 does not alter those figures. This tests only the added
currents' **toroidal** energy on those shells. It is not a bound on
ribbon voltages, the full radially integrated energy, or the
time-dependent solution.

The manufactured gradient also gives a short, decisive first dynamic
test. At the instant of a finite step the magnetic state is continuous.
Relative to the unstepped solution, the ionospheric electric field has
not changed and the imposed upper difference is a surface gradient.
Surface Faraday therefore gives **zero change in both normal magnetic
rates at switch-on**. The unknown response is the magnetic field of
the changing currents with those two normal rates fixed. Its *full*
magnetic energy is required, including the poloidal part and all
mutual work. Its ribbon flux rate must cancel the imposed endpoint
voltage. This special switch test does not fix either normal rate
during subsequent evolution or for a drive with nonzero surface curl.

Periodic FAC refinement: results on the same trajectory
-------------------------------------------------------

Adding longitude orders 9–16 to the closed-line FAC moves the two
distant, finite-width ribbons much closer to Faraday's law. The return
currents are defined by field-line labels, not by fitting any measured
voltage. The 157 preceding current patterns, the separating sheets and
both boundary laws are unchanged; the 16 added magnetic-potential
partners evolve independently. Each trial was re-equilibrated and
evolved, crossing two magnetic shell rules with two poloidal source
rules. Here are the induced errors on the finest trajectory:

.. csv-table:: Fixed physical circuits, 0.5 s after a step (mV)
   :header: "Observation", "Before", "After"

   Remote 100 km circuit (signed), −15.620, −1.021
   Remote 250 km circuit (signed), −21.275, −0.048
   Four sharp closed circuits (RMS), 9.134, 2.125
   Eight sharp upper-connected circuits (RMS), 4.192, 4.141
   Three other 250 km circuits (RMS), 0.361, 1.335

The apparent precision of the smallest answer is not an uncertainty
bound. Changing the shell rule moves the 100 km answer by 0.53 mV;
changing the poloidal source rule moves either answer by less than
0.001 mV. With the longitude space already at order 16, omitting the
13 meridional returns and their partners gives **+3.242 mV** on the
remote 250 km circuit, rather than **−0.048 mV**. Refining one family
does not replace refining the other. The two remote switch-on errors,
**−3.58 and +4.74 mV**, have not converged to zero.

For scale, the electric and magnetic terms on the remote 250 km
circuit each have magnitude about 647 mV at 0.5 s. Continuing the lower
magnetic scalar along both legs through degree 640 changes their signed
balance by only −0.00026 mV on this trajectory. The bound on the omitted
terms of that continuation alone is 0.089 mV, larger than the measured
0.048 mV imbalance. The latter is not a certified accuracy.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/periodic-current-four-trajectory-validation-20261119.png
   :alt: Actual re-solves reduce the two remote half-second errors, but do not improve every other circuit.

   Left: signed values; vertical bars span all four assemblies.
   Right: withheld observations on the finest assembly. Orders 10 and
   12 include their potential partners; the two order-16 cases isolate
   the effect of adding these partners.

The finer trajectory passes several distinct checks. Two quadrature
rules for the gap-plus-lower-ball field energy give a maximum interval imbalance
of 1.72 J, against net transfers of 44.8, 214.4 and 84.0 MJ. All
represented magnetic cross terms are included. This is not a bound
on angular degrees beyond the represented poloidal field. The 96
Ampère loops close within 0.00050 A for up to 1,152 A enclosed;
40 cross the separating sheet. At 0.5 s, lower and upper patch
Faraday errors are respectively 0.000592 and 0.000000224 nT/s RMS.
A second time integrator reproduces the twenty circuit residuals to
0.00010 mV at 0.5 s. Direct IGRF tracing at 45 locations on the five
finite footprints agrees with the simulation chart to within 0.056 m.
None of these measurements replaces the nonzero ribbon residuals.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/periodic-current-four-trajectory-validation-20261119-physical.png
   :alt: Same-trajectory switch-on response, finite surface Faraday residuals and two independently evaluated magnetic-energy budgets.

   Equal symbols on the patch plot can represent different longitudes,
   buffer widths or legs. Flux-rate error is normalized by the physical
   area of each patch. In the energy plot the two curves measure the
   same magnetic trajectory with different volume quadratures.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/periodic-FAC-m9-16-physical-fields-k64-m80-20261119.png
   :alt: Radial FAC from the added periodic modes and change in total induced radial field on one closed IGRF leg.

   At 0.5 s, top shows **only** the added FAC contribution (radial
   component); bottom shows the change of the **whole** radial field
   response relative to the previous solution. Circles mark the five
   finite observing bundles. Longitude refers to the field-line apex,
   not longitude at the ionospheric footprint.

Which closed-current error can be reproduced?
---------------------------------------------

At a step of the imposed *upper* electric drive, the magnetic field
and sheet current are continuous. This benchmark does not change the
lower forcing, so the **induced** electric circulation at that instant
is zero on a closed ribbon with both endpoints on the ionosphere.
Faraday consequently requires zero induced flux rate on that circuit;
this statement does not use displacement current or time differencing.

There is a useful way to locate a violation without declaring the
discrete equations to be an independent test. Write the weak evolution
as :math:`H\dot x+Wx+a f=0`. Let :math:`F` measure the physical
ribbon flux and :math:`e` its lower electric circulation; determine
its discrete test field from :math:`H^Tz=F^T`. The induced imbalance
is then

.. math::

   \Delta\mathcal R=(e-z^TW)\Delta x-\Delta a\,z^T f .

At switch-on only the last term remains. It measures how strongly the
discrete closed-ribbon test responds to the upper drive. At later
times the two terms can cancel. Thus a small error at 0.5 s neither
establishes a small startup error nor proves that arbitrary exterior
drives are represented correctly. Independently integrated electric
and magnetic fields, not this identity, are the physical test.

On the 250 km circuit the three contributions at 0.5 s are +4.737 mV
from the drive step, −9.661 mV from the lower-boundary response and
+4.875 mV from the upper-boundary response. They nearly cancel. At
switch-on there is no such cancellation. Freeing both boundary-normal
field rates through degree 192 and re-solving the current rates at that
same instant changes the two remote circuits' RMS from 4.19811 to
4.19808 mV. This isolates a useful next test: refine how the current
and its magnetic field couple to the upper boundary, compare both
closed and upper-connected circuits, and keep the drive and measuring
paths fixed. Simply shortening the time step cannot remove this error.

Why the periodic current directions were tested
-----------------------------------------------

The independent test is Faraday's law on a *fixed physical circuit*:
:math:`\mathcal R=\oint_\Gamma\mathbf E\cdot d\mathbf l+
d\Phi_\Gamma/dt`. Its electric arcs lie on the ionosphere; the magnetic
flux includes both curved IGRF legs. It should vanish even when the
circuit is not used to obtain the solution. A small total-energy error
or a well-solved matrix equation does not imply that it does.

Starting with 144 current directions, extend the global closed-line
return in apex radius and longitude from polynomial/Fourier orders
(2, 2) to (3, 3). Retain every original FAC and separating sheet.
The final trial adds 13 current directions and 13 independently evolving
magnetic-potential partners. Five choices of current and potential space
were each re-equilibrated and evolved with four combinations of magnetic
shell and poloidal source quadrature. On the finest of these histories:

.. csv-table:: Independent Faraday errors at 0.5 s, in mV
   :header: "Fixed circuit or group", "144 currents", "157 currents with partners"

   Three 250 km circuits in the previously refined quadrant (RMS), 1.003, 0.361
   Twelve sharp circuits (RMS), 5.855, 6.287
   Remote 100 km footprint (signed), −13.767, −15.620
   Remote 250 km footprint (signed), −18.248, −21.275

The two remote footprints are centred at different apex radii at the
same apex longitude (4.6 rad); this is **not** a width sweep at one
position. Both steady circulations are within 0.0013 mV of zero. At
0.5 s the 250 km electric and magnetic terms are +647.123 and
−668.397 mV. On this same history the energy imbalance across the
three intervals is 0.13, 1.17 and 1.70 J against 44.8, 214.4 and
84.0 MJ of net input, including the lower ball and all cross terms.
The 96 volume Ampère loops include 40 crossing a separating sheet.
The 13 newly represented current tests close within 0.00000047 mV
at 0.5 s. These checks establish neither convergence of the withheld
circuits nor failure of the continuum equations.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/global-current-four-trajectory-physical-validation-20261119.png
   :alt: Global current refinement improves the three quadrant circuits but increases the transient Faraday error on both remote footprints.

   Left: signed imbalance; bars span the four quadrature combinations,
   not confidence intervals. The apex-only and longitude-only cases
   are alternative trials. Right: fixed observers, before and after
   the full refinement.

The new global directions redistribute FAC among apex radii. None
directly changes its integral over apex radius at a fixed longitude:
its transport vanishes at both apex endpoints. To distinguish an error
in that integral from a change of return path, write the remote
circuit's longitude transport as :math:`\rho(u)G(v)`. Let
:math:`w(u)` be the model's unit-integral periodic-return density and
:math:`D(u)=\int_a^u(\rho-w)\,du'`. The sum of the apex transport
:math:`DG'` and longitude transport :math:`wG` has exactly the
original FAC. The difference is a divergence-free ionospheric sheet
with stream :math:`DG`; its magnetic work is determined by the normal
field on the two lower footprints. At 0.5 s this sheet accounts for
−1.839 and −0.060 mV on the 100 and 250 km circuits. The respective
remaining −13.781 and −21.214 mV are work on the FAC-carrying currents
**including** their required ionospheric returns. This identity does
not change the model or assume pointwise resolution at the separator.

Independently integrating the poloidal and toroidal field of
:math:`wG` on that very trajectory gives the following split. Use
:math:`\langle G\rangle` for the longitude mean. This last piece
has zero FAC and is measured as a sheet with stream
:math:`\langle G\rangle(\int_a^u w\,du'-1)`; its two grazing
edge terms cancel. The redistribution column is obtained by subtraction.

.. csv-table:: Signed contributions at 0.5 s (mV)
   :header: "Footprint", "Sheet with stream DG", "Longitude mean", "Longitude-varying part of wG", "Apex redistribution", "Original"

   100 km, −1.839, +0.00016, −18.018, +4.237, −15.620
   250 km, −0.060, +0.00016, −17.825, −3.390, −21.275

This new magnetic-work calculation recovers the original circuits
independently to 0.062 and 0.023 mV, **without** subtracting those
differences from the results. Changing the toroidal shell rule moves
the two :math:`wG` measurements by 0.061 mV; changing the poloidal
source rule moves them by less than 0.00001 mV. The directly measured
work of the already represented longitude Fourier orders 1–8 in these
two tests is +0.00013 mV each (omitted native lower-arc harmonic bound
0.024 mV). Thus the large *test residual* is in longitude orders above
eight, not in the mean or the first eight pairs. That does not yet
identify the degree needed for a converged *solution*.

As a separate check, continue the discrepancy between the original
103 currents' native and represented lower sheet scalars along both
curved legs, with the upper magnetic scalar held fixed. Including the
decaying solid harmonic and its upper image instead of only the bare
lower arc changes the two remote results by +0.00152 and −0.00026 mV
through degree 640. Bounds on the *extra* omitted leg and image terms
are 3.96 and 0.090 mV; they are not bounds on the entire Faraday
error. This tests the observation on a fixed state and is not another
energy calculation or a re-solve with a different lower scalar.

What the earlier local refinement establishes
---------------------------------------------

On **three withheld 250 km closed circuits**, adding 25 smooth current
patterns cuts the 0.5 s Faraday imbalance from 5.66 to 1.61 mV RMS.
Giving their magnetic normal traces independent potential coordinates on
both boundary spheres reduces it further to **1.02 mV** on the finer
magnetic integration rule (**0.91 mV** on the coarser one). This is a
re-equilibrated, time-dependent solution, not a correction to an archived
field. The electrical line integral and the changing magnetic flux are
measured independently. Their individual RMS magnitudes there are 524
and 524 mV. The twelve separately traced thin ribbons do **not** yet
show spatial convergence.

The physical trial functions are simple: for apex radius
:math:`u` and periodic apex longitude :math:`v`, the ionospheric return
transports :math:`I^v=U_i(u)V_j(v)`, and its field-aligned current
transports :math:`U_i(u)V'_j(v)\,du\,dv` with opposite outward signs
on the two legs. The same amplitudes describe both. Compact cubic
functions sit on nested, fixed knots in apex radius and the longitude
quadrant :math:`0\le v\le\pi/2`. They are **additional** currents:
none of the previous FACs or separating sheets is removed, and the
quadrant is not a physical boundary. New harmonic potential partners,
when included, have independently evolved amplitudes. No measured
voltage is used to choose the currents or potentials.

.. csv-table:: Three withheld circuits, induced Faraday imbalance (mV RMS)
   :header: "Additional spatial freedom", "0+", "0.5 s", "5 s", "20 s"

   Original, 1.306, 5.657, 0.275, 0.050
   1 current + partner, 2.647, 4.854, 0.323, 0.066
   5 currents + partners (finer longitude), 2.074, 4.519, 0.232, 0.020
   5 currents + partners (finer apex), 2.339, 2.923, 0.199, 0.176
   25 currents (original potentials), 0.534, 1.609, 0.108, 0.052
   25 currents + 25 partners, 0.443, 1.025, 0.118, 0.043

Here the same 218-shell toroidal integration is used to evolve and
measure each field. The crossed study separately varies that integration
(angular orders 48/48 or 64/80; 162 or 218 shells) and the physical
poloidal source integrals (96 or 128 radial points, with 16 or 24
points per angular panel). All four histories retain harmonic degree
192 and solve both equilibrium and evolution anew:

.. csv-table:: Enriched 0.5 s Faraday imbalance, mV RMS
   :header: "Shells", "Source points", "Wide (fixed observer)", "Wide (matched observer)", "Twelve thin (fixed observer)"

   162, 96, 0.910, 0.910, 5.804
   162, 128, 0.908, 0.908, 5.804
   218, 96, 1.004, 1.026, 5.855
   218, 128, 1.003, 1.025, 5.855

The fixed observer keeps the same flux and voltage measurement rules
in all four cases. On the finest trajectory it measures 5.542 mV
before enrichment and 1.003 mV afterwards. The matched observer also
refines the toroidal measurement of the wide paths. Two resolutions
give a sensitivity check, not an asymptotic extrapolation or error bound.
At steady state the three circuit voltages are
0.00044 mV RMS before and 0.00048 mV after refinement; they do not
explain the transient imbalance. Restoring the full two-sphere normal
rate through degree 192 at each fixed state, followed by a new solution
for the current rates, changes 1.025 to 1.007 mV at 0.5 s
(twelve thin paths: 5.855 to 5.882 mV). This last
comparison tests instantaneous rates; it does not evolve 74,496 free
potential coordinates.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/local-current-balanced-four-trajectory-validation-20261119.png
   :alt: Faraday imbalance versus current and potential space for the wide circuits, and signed before/after errors on all fifteen independent paths.

   All comparisons use the same physical paths. In A the intermediate
   five-current grids refine different directions, not each other; all
   nonzero cases have potential partners except the penultimate one.
   In B, :math:`u,v` denote ribbon direction, and 0.7 and 4.6 are
   apex longitudes in radians. Cap labels 0 and 1 designate the two
   upper-connected legs. Error can increase outside the new quadrant.

On the finest trajectory the 0.5 s thin-ribbon RMS is 5.86 mV,
compared with 5.56 mV before enrichment.
The largest signed defect is −16.06 mV on the closed longitude ribbon
at 4.6 rad, outside the new current patch: its electric and magnetic
terms are +746 and −762 mV. The upper-connected longitude ribbon on
leg 0 at 0.7 rad gives −9.86 mV (+2.096 and −2.106 V). At the same
time the 96 interior Ampère loops agree within 0.00049 A for currents
up to 1,151 A and the lower-boundary current error is below 0.00025 A.
Independent field-energy imbalances over the three time intervals are
0.13, 1.18 and 1.70 J against net inputs of 44.8, 214.4 and 84.0 MJ;
using the coarser volume measurement on this *unchanged* trajectory
gives 0.15, 1.25 and 1.72 J. The corresponding finer-rule imbalances
for the response field alone are −0.00024, 0.0755 and 0.0760 J.
These include the lower ball and the mutual energies of all currents,
sheets and free potentials. The lower-boundary surface Faraday
imbalance still measures 0.00058 nT/s RMS at 0.5 s.

The 25 physical current-test voltages were measured separately using
their two electric arcs and magnetic source/gradient work. They had a
6.21 mV imbalance RMS before inclusion; afterwards it is 0.00136 mV
with the coarser source/work measurement and 0.0000073 mV with the
finer. These are tests of the represented equations, not 25 withheld
predictions. An independent second-order implicit time integrator agrees
with the exponential solution at 0.5 s within 0.000020 mV on the
twelve thin paths and 0.0000015 mV on the wide ones.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/local-refinement-physical-fields-k64m80-20261119.png
   :alt: Field-line coordinates: additional radial current confined to the first longitude quadrant and a distributed change in the total radial magnetic field.

   Lower footpoints on closed IGRF leg zero at 0.5 s. The top panel is
   **only** the added current; the bottom panel is the change in the
   **entire** induced field between separately evolved models. The
   circles are the three withheld circuits, not observations used in
   the fit. Longitude is the field-line apex label, not geographic
   longitude. Color bars are in fA/m² and fT, respectively.

On the remote 4.6-radian path the local return contributes zero
direct electric voltage, but its magnetic field extends outside its
footprints. To avoid attributing large cancelling coefficients to large
physical changes, split the *total* magnetic field into the harmonic
continuation of its two radial traces and the remaining current field
with zero normal on both spheres. On enrichment the corresponding flux
rates change by −0.151 and −1.346 mV, while the electric voltage changes
by +0.167 mV. Together they account for the change from −14.729 to
−16.058 mV. This is a decomposition of the observed change, not an
explanation of the entire −16.058 mV. Reintegrating the same thin path
at the higher contour order changes the original measurement of the
enriched solution by only 0.0024 mV.

This identifies a limitation of the original **finite current and
potential spaces**. It neither demonstrates uniform convergence over
the sphere nor establishes a defect in the continuum mapping equation.
The signed results and the independent fields used to normalize them are
in ``local-current-balanced-four-trajectory-validation-20261119.json``.

Finite circuits outside the refined quadrant
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Yes. At the same apex longitude (4.6 rad) we independently averaged
closed circuits over **100 and 250 km** footprints. Both use a 7.5°
longitude arc. Their apex radii are 1.45625 and 1.35 reference radii,
respectively: the broader family lies farther inside the closed region
so that no circuit is clipped at the separator. The two widths are
therefore not a controlled width sweep at one apex. Neither circuit
enters the solve.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/remote-finite-ribbon-validation-20261119.png
   :alt: Signed Faraday imbalance on the remote 100 and 250 km circuits across six spatial trials, and over time following the upper load step.

   The same two physical circuits throughout. Whiskers bound the
   unresolved harmonics of the bare lower-sheet flux on the finest
   history; they are not whole-model error bars. Markers are the
   measured times, and the lines only connect them.

.. csv-table:: Induced Faraday imbalance at 0.5 s on the finest trajectory (signed mV)
   :header: "Added current and potential space", "Remote 100 km", "Remote 250 km"

   Original, −12.36, −15.20
   5 currents + partners (finer longitude), −13.35, −16.90
   5 currents + partners (finer apex), −11.89, −14.77
   25 currents (original potentials), −14.11, −18.78
   25 currents + 25 partners, −13.77, −18.25

The steady total voltages on the two enriched circuits are −0.00069
and −0.00168 mV. After the step the signed imbalances are +0.90 and
+11.65 mV at switch-on, +0.97 and +0.94 mV at 5 s and +0.28 and
+0.015 mV at 20 s. Integrating over 0.5–5 s gives −10.22 and −12.99
mWb; an endpoint voltage and an interval flux are not interchangeable.

These measurements include the native joined-shell toroidal field for
all 144 currents. Measuring that contribution the same way on the
twelve thin paths changes the worst −16.06 mV result by less than
0.004 mV. For the finite footprints the lower sheet's own magnetic
flux was also evaluated from its actual scalar field for the first 103
currents; the other 41 retain their degree-192 representation in the
model. Two evaluations, one integrating the field and one integrating
the circuit's kernel, agree within 0.000001 mV at 0.5 s. The four
surface charts integrate to :math:`4\pi` steradians. Raising the degree
of this **observation only** from 448 to 640 changes the remote values
by 0.017 and 0.002 mV. At degree 640 the Cauchy–Schwarz bounds on
the omitted part of **this term** are 0.625 and 0.020 mV. These are
not uncertainty bounds on the full trajectory or the volume field.

Finally, at the *same saved state*, imposing the surface Faraday rate
for every harmonic through degree 192 on both spheres and re-solving
the coupled current rates gives −13.96 and −18.25 mV. This is an
instantaneous test, not a time integration with unrestricted potentials.
Taken together, the checks rule out a narrow wire, the lower sheet
measurement, and the projected instantaneous normal rate as explanations
of the remote 250 km discrepancy. They do **not** establish convergence
of the global evolving current space or invalidate the continuum
Faraday identity.

Baseline: refining the potentials without the local currents
------------------------------------------------------------

**The prior 119-direction current space does not reproduce local transient Faraday
mapping on independent 250 km circuits.** This is a result for the
finite experimental model, not a falsification of the continuous gap
equations. It persists when the current-generated magnetic field and
the independently evolving potentials on both spheres all extend to
degree 192. Refining the magnetic-volume integration alone is not the
next test.

.. csv-table:: Three withheld circuits, induced Faraday imbalance (mV RMS)
   :header: "Free boundary field", "0+", "0.5 s", "5 s", "20 s"

   Degree 128, 3.899, 2.597, 0.196, 0.036
   Degree 176, 3.155, 5.251, 0.493, 0.017
   Degree 192, 1.306, 5.657, 0.275, 0.050
   Degree 192 plus seven surface-response fields, 1.306, 5.633, 0.265, 0.045

Each row is a new equilibrium followed by an actual evolution under the
same 20% upper-boundary drive step; the table uses the finer magnetic
integration rule for both solving and observing. On the coarser rule
the degree-192 results at switch-on and 0.5 s are 1.315 and 5.669 mV.
The wide circuits are held fixed, and both their electric line integrals
and their magnetic fluxes enter the comparison. No validation voltage
selects any of the additional fields.

Three controls distinguish the causes:

* **Surface Faraday versus interior flux.** Hold each saved state fixed
  and test its actual electric work against *every* boundary harmonic
  through degree 192. This determines the complete radial magnetic
  rate on each sphere. Restore the corresponding harmonic field in
  the gap and re-solve the current rates. At 0.5 s the wide-circuit
  imbalance changes from 5.65713 to 5.65715 mV on the finer trajectory;
  the current readjustment above the normal-field restoration is only
  0.0000032 mV RMS. This is a comparison of vector fields at one
  state, not a full 74,496-coordinate potential evolution. A separate
  check actually evolves four, then seven, independent missing
  surface-response fields determined from the *coarse* trajectory.
  The finer 0.5 s results are 5.640 and 5.633 mV. Surface errors can
  feed back, but these measured missing directions make little
  difference to this discrepancy.
* **Which current is tested matters.** The five included closed
  circuits give 0.00105 mV RMS at 0.5 s. Remove just one of their
  current patterns, keep the observer and both boundary spaces
  unchanged, and re-solve. The five resulting individual absolute
  errors are 1.88, 1.70, 2.77, 13.16 and 7.13 mV. On the three
  circuits *never* used as trial currents the 0.5 s RMS falls from
  8.47 to 5.66 mV as zero through five local patterns are included
  (6.34 mV for the central pattern alone). Inclusion tests the
  equation and its independent flux measurement, not spatial
  generalization.
* **Test-current coverage, independent of voltage.** Project the
  transported FAC measures of those last three circuits onto the
  closed FAC trace of the whole current trial, allowing all its
  independent amplitudes to vary. In the label norm
  :math:`L^2(du\,dv)` the unrepresented fractions are 93.03%, 92.53%
  and 99.34%; the two integration rules differ by less than 0.001
  percentage points. Here :math:`u` is apex radius, :math:`v` the
  periodic apex longitude. This is **not** a voltage error bound
  and does not say these FACs occur in the driven solution. It shows
  why agreement on five chosen weak tests cannot be extrapolated to
  nearby tests. Refining the radial source shapes alone with longitude
  order held at 8 barely changes this result.

For the degree-192 trajectory with seven extra fields, the independent
96-loop current discrepancy is at most 0.000485 A (up to 1,151 A
enclosed); the lower surface imbalance is below 0.000244 A. The three
total magnetic-energy imbalances are 0.127, 1.180 and 1.699 J for net
inputs of 44.8, 214.4 and 84.0 MJ, including both boundaries, the lower
ball and all mutual terms. The corresponding response-only imbalances
are −0.00033, 0.0756 and 0.0760 J. The twelve separately integrated
thin ribbons still give 5.56 mV RMS at 0.5 s. These checks use the
identical saved trajectory; neither a power balance nor a passing
current check supplies the missing local Faraday identity.

The four older potential patterns are *combinations* of the archived
coordinates, not four individually current-free columns. Undoing the
stored change of coordinates cancels their FAC to roundoff. The
81–192 pattern then agrees with its free-potential representative
in the eight-circuit flux vector to 0.0013% and in the two orientations
of boundary work to about 0.013% or better. Comparing a single mixed
solver column instead would give a spurious 30% flux discrepancy.
The corrected comparison does not change a trajectory.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/paired-potentials-and-independent-current-coverage-20261119.png
   :alt: Actual Faraday errors after the drive step, errors on five independently withheld circuits, and the unrepresented fraction of three current patterns.

   A: Points show finer integrations, small horizontal marks coarser
   ones. B: Each orange square uses its own re-solved history with
   that current omitted. C: The norm is of the transported current
   source, not of the solution error. Numerical inputs, history
   hashes and observations are indexed in
   ``paired-potentials-and-independent-current-coverage-20261119.json``.

What the added closed currents establish
----------------------------------------

On the **same re-equilibrated trajectory**, volume and sheet currents,
interface traces, and independently integrated magnetic energy agree
with the upper-load step on the tested scales. **The local
Faraday law after the step has not converged.** Its test is
:math:`\oint E\cdot d\ell + d\Phi_b/dt=0`: integrate the boundary
electric fields and independently reconstruct flux through the entire
curved field-line ribbon. Neither displacement current nor a
finite-difference approximation to the time derivative enters.

Sixteen smooth closed currents add longitude-dependent, apex-integrated
FAC that the meridional returns cannot provide on their own. They have
no upper return and no separating sheet of their own. Both original
sheets and all original current directions are retained. Matching
magnetic potentials on the two spheres are independent evolving
coordinates, not a potential prescribed at every instant. The following
are *induced* imbalances (pre-step subtracted). The four rows are four
actual steady-start time integrations. The same three 250 km circuits
are withheld in every solve; each row uses its own magnetic field rule.

.. csv-table:: Faraday imbalance on withheld finite-width circuits (mV RMS)
   :header: "Current/potential space", "Angular K/M; radial global/minimum", "0+", "0.5 s", "5 s", "20 s"

   Original, 48/48; 80/6, 1.059, 1.379, 0.259, 0.148
   Enriched, 48/48; 80/6, 3.730, 2.699, 0.202, 0.033
   Original, 64/80; 112/8, 1.481, 1.591, 0.318, 0.142
   Enriched, 64/80; 112/8, 3.899, 2.597, 0.196, 0.036

The twelve independently traced thin ribbons give a different spatial
picture. On the finer trajectory their switch-on RMS drops from 4.764
to 3.532 mV, while at 0.5 s it rises from 2.700 to 3.190 mV. Changing
their path-integration rule moves the enriched switch-on result by
0.0013 mV RMS. Before the step their total RMS is 0.00073 mV. Neither
poor line quadrature nor failure to find the steady start explains the
millivolt transient. At switch-on the *increment* in lower electric
voltage is zero: the state and conductance are continuous and only the
upper drive steps. This is why a closed circuit without an upper end
specifically tests the magnetic flux rate at that instant.

For the finer enriched trajectory:

* On 96 interior loops the maximum magnetic-circulation minus
  transported-current error is 0.00048 A (maximum current 1,151 A);
  for the rates it is 0.00105 A/s (maximum 48.6 A/s). Surface current
  balance on the lower patches is within 0.00024 A. The independent
  two-sided footprint test gives a tangential electric jump below
  :math:`4.1\times10^{-10}` V/m, and a normal-current defect below
  :math:`1.4\times10^{-6}` A/m for jumps up to 0.00167 A/m.
* Across both electrical boundaries the field-energy changes minus
  the supplied work are 0.14, 1.16 and 1.71 J for net inputs of
  44.8, 214.4 and 84.0 MJ. Applying the physical energy integral to
  the **perturbation alone** gives 0.0024, 0.073 and 0.076 J for
  inputs of 0.69, 18.6 and 11.2 MJ. These include the gap, lower
  ball, both potential fields, FACs, sheets and their cross terms.
  The old/new toroidal mutual uses reciprocity; its discretization
  is checked by changing both angular and radial rules on the fixed
  trajectory. The net budget is not an uncertainty for a local loop.
* At fixed magnetic-field degree 192 and fixed currents, the
  independently solved switch-on error on the wide circuits is 3.90,
  3.16, 2.19, 1.58 and 1.31 mV at free-potential degrees 128, 176,
  188, 191 and 192. Whenever a harmonic is not free, the calculation
  restores its tied field to **both** work and flux. The 81--192 pure
  potential becomes redundant only at the final cutoff. Degree 128
  reproduces the measured time-solver result to 0.000003 mV on the
  finer run. This isolates a representation error; degree 192 is a
  **switch-only** result of this control; see the actual degree-192
  histories above. Varying the
  number of longitude modes still gives non-monotone circuit errors.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/longitude-step-resolved-radial-fields-20261119.png
   :alt: Signed change in radial magnetic field on the two spheres in geographic longitude and geocentric latitude.

   Both panels show the same 20 s response relative to the same
   steady start. The dashed curves are the traced separating
   footprints and the upper grazing curve. Symbols mark the centre
   footprints, not infinitesimal substitutes for the finite circuits.
   The two colour scales are in nT and have different ranges.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/longitude-step-local-and-global-validation-20261119.png
   :alt: Signed Faraday errors on twelve thin circuits; finite-width circuit response, Ampère and independent energy budgets on the enriched IGRF trajectory.

   The signed thin-ribbon errors, wide-circuit time response, interior
   current integrals and two energy budgets test different identities.
   Their numerical errors should not be pooled into one percentage.

Current result
--------------

The steady electric mapping and the measured current and energy balances
are much more accurate than Faraday's law on independent circuits after
the drive changes. **Full transient Faraday closure is not demonstrated.**
The test is the signed sum of the actual loop voltage and the rate of
magnetic flux through that same fixed field-line ribbon. Its target is
zero in this model; displacement current is not involved. During an
interval we use the difference of the magnetic endpoint states and the
integrated electric voltage, not a finite difference substituted for the
instantaneous magnetic rate.

In the switch-on experiment below, both the free potential degree and
the degree of the current-generated poloidal field are increased together.
The current patterns, geometry, loads and degree-192 magnetic measurement
are held fixed. The 15 additional meridional current patterns are included.
The five retained circuits have their own physical test currents in the
evolution equations; the three withheld circuits are equally wide but do
not. The twelve narrow circuits include both upper-connected and closed lines.

.. csv-table:: Induced switch-on Faraday imbalance (mV RMS)
   :header: "Poloidal and potential degree", "12 narrow", "5 retained (250 km)", "3 withheld (250 km)"

   128, 6.059, 0.6731, 1.681
   160, 5.147, 0.1914, 1.351
   192, 4.655, 0.00124, 1.063

At degree 192 the two resolved normal-field rates agree with surface
Faraday at switch-on by construction in this control. The nonzero ribbon
voltage tests something else: magnetic flux *between* the boundaries.
Normal-field agreement does not ensure agreement on that flux.

The toroidal part of the magnetic energy matters here. With the angular
mesh unchanged, refining the radial integral of the toroidal field takes
the three withheld circuits from 1.956 to 1.063 mV RMS. Cross the two
measurements with the two solves: measuring the old solution more
accurately gives 2.011 mV; re-solving and measuring with the *old*
rule gives 1.055 mV. It is mainly the calculated magnetic response
that changed. This isolates a numerical contribution without changing
the physical load, smoothing a current sheet, or fitting a circuit. Two
rules alone do not establish a converged answer.

For a genuinely time-dependent comparison the added degree-25--128
potentials are independent evolving coordinates paired with the
current-normal patterns. They are not eliminated at each time step.
At degree 32 we can compare the same construction to evolving *every*
extra harmonic: the largest difference on the fifteen test circuits
is below 0.032 mV, including interval means. That control does not bound
all omitted potential directions at degree 128. The degree-192 results
in the table above are **switch-on rates**, not a degree-192 trajectory.

On the degree-128 potential trajectory with the degree-192 poloidal
field and the finer of the two radial integrals, the withheld-circuit
RMS is 1.059, 1.379, 0.259 and 0.148 mV at 0+, 0.5, 5 and 20 s.
The corresponding integrated imbalances are 0.469, 3.769 and 1.890 mWb.
On this same history:

* Beyond 250 km from the separating footprint, the largest relative
  steady endpoint mapping RMS on the three connections is below
  :math:`3.7\times10^{-7}` on both independent sampling rules.
* The maximum current imbalance is 0.00024 A on the lower boundary
  and below 0.00049 A on 96 volume contours, against currents up to
  1151 A. The contours include those that cross the sheet.
* Field energy change plus net outward work is 0.15, 1.19 and 1.72 J
  on intervals supplied with 44.8, 214.4 and 84.0 MJ. The calculation
  includes the lower ball, gap, field-aligned and separating-sheet
  currents, boundary potentials and their mutual energies. This is a
  global balance, not a numerical uncertainty for an individual ribbon.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/physical-harmonic-validation-trajectory-20261119.png
   :alt: Independent steady endpoint fields, volume current, transient circuit voltage and integrated energy on one identified IGRF trajectory.

   All panels use one steady start and one upper-boundary step. The
   five retained and three withheld circuits have the same physical
   width; their differently sized errors are not a difference in scale.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/physical-harmonic-validation-convergence-20261119.png
   :alt: Balanced angular refinement compared to changing the toroidal energy and flux integrals on fixed physical circuits.

   The last point on the right changes both the angular mesh and the
   radial rule. It is not a fourth level of radial refinement.

What the crossed refinements establish
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The next four solves cross two radial rules with two angular spaces
for the toroidal field. Everything else, including the steady state,
the step, the 103 current directions and the physical circuits, is
unchanged. The same three withheld circuits give:

.. csv-table:: Faraday imbalance on three 250 km circuits (mV RMS)
   :header: "Meridional intervals / Fourier order", "Radial rule (global / panel minimum)", "0+", "0.5 s", "5 s", "20 s"

   48 / 48, 80 / 6, 1.059, 1.379, 0.259, 0.148
   48 / 48, 112 / 8, 1.041, 1.578, 0.318, 0.142
   64 / 80, 80 / 6, 1.505, 1.399, 0.259, 0.147
   64 / 80, 112 / 8, 1.481, 1.591, 0.318, 0.142

At switch-on the angular change persists with either radial rule.
For the inner-east and outer-west circuits, on the finer radial rule,
the signed angular changes are +0.679 and +0.562 mV. Of these,
+0.299 and +0.265 mV come from the magnetic response itself; +0.380
and +0.297 mV come from the magnetic flux measurement. The third
circuit changes by −0.085 mV. Tests at fixed radii in the lower gap
separate longitude, meridian and quadrature: changing the longitude
order accounts for most of the change on the first two circuits. The
effect is not confined to metres from the separating sheet. It does
not establish uniform convergence in longitude.

The joint trajectory closes global magnetic energy to 0.14, 1.15 and
1.71 J over the three intervals. Its independently traced interface
has a maximum steady/evolving tangential electric jump of
:math:`3.99\times10^{-10}` V/m over the sampled states. The 96 volume
contours give at most 0.00047 A imbalance against up to 1151 A.
These results **coexist with** the nonzero local Faraday imbalances.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/joint-four-trajectory-physical-validation-20261119.png
   :alt: Two crossed radial and angular refinements, changes in magnetic response and measured flux, the local Faraday residual and same-trajectory energy imbalance.

   Each angular and radial setting is a re-solve, not just a different
   measurement of a fixed field. The three withheld paths are not test
   equations in any of the four solves.

One specific deficiency in the *current space* can be tested without
altering the boundary laws. Write the transported closed FAC density in
apex radius :math:`u` and apex longitude :math:`v`. A meridional return
contributes :math:`\partial_u I^u`; if its transport vanishes at both
apex limits, its apex integral is zero at **every** longitude. An
azimuthal return :math:`I^v=w(u)G(v)`, with :math:`\int w\,du=1`, supplies
the missing longitude moment :math:`G'(v)` without adding a boundary
state. The original current space already supplies some of this moment;
the identity is not an argument that every new direction is needed.

On the 48/48 angular rule, adding sine/cosine pairs through longitude
order 2 lowers the degree-192 switch-on error to 0.473 mV; orders 6 and
8 instead give 5.879 and 1.315 mV. The original result is 1.063 mV.
This is a controlled switch-rate experiment, not a new full trajectory
or a reason to select order 2 using the withheld circuits. Closing the
new current equations does not guarantee closure of other physical
circuits. The extra currents remain a validation experiment.

The current evidence is indexed in
``same-trajectory-harmonic-partners-physical-validation-20261119.json``.
The signed switch-on measurements for every combination of energy and
flux rule are in
``crossed-toroidal-energy-and-physical-flux-on-eight-closed-tests-20261119.json``.

Earlier angular and boundary-energy controls
--------------------------------------------

Two changes can be distinguished experimentally. First, computing the
scalar field's self-energy on its actual boundary, while retaining the
current, sheet and potential cross terms, changes the twelve-ribbon
switch-on mismatch from 21.58 mV RMS to 8.13 mV with only the lower
boundary changed, 20.02 mV with only the upper changed, and 8.42 mV
with both changed. The lower-boundary representation matters most in
this comparison; not every individual circuit improves.

Second, the table crosses the angular degree of the **current-generated
poloidal field used to evolve the state** with the degree of its **free
boundary potentials**. Each entry is a re-equilibrated solve of the same
physical step, measured with the same twelve oriented circuits. Each
entry gives switch-on RMS in mV, then the 0.5–5 s flux imbalance in mWb.

.. csv-table::
   :header: "Poloidal field degree", "Potential degree 13", "Potential degree 24"

   96, 9.93 / 13.42, 9.38 / 13.39
   128, 8.43 / 9.82, 7.86 / 9.80
   160, 7.38 / 8.23, 6.86 / 8.20
   192, 6.88 / 8.19, 6.41 / 8.12

On the degree-192 solve with degree-24 free potentials the residual is
6.41, 2.51, 1.57 and 0.16 mV RMS at 0+, 0.5, 5 and 20 s. At switch-on
the eight upper-connected ribbons have 5.31 mV imbalance against
46.25 V RMS of applied loop voltage.
The four closed ribbons have **zero** change in applied loop voltage,
yet an 8.18 mV RMS change in reconstructed magnetic flux rate. A
percentage of their drive would be undefined. The integrated magnetic
energy change plus outward work on this same trajectory is 0.15, 1.19
and 1.72 J over the three intervals, with 44.8, 214.4 and 84.0 MJ of
net input. This tests the energy of the represented magnetic field,
not a bound on missing angular scales or on local circulation.

Hold the degree-192 flux measurement fixed instead. The three degree-24
potential trajectories give 7.20, 6.64 and 6.41 mV as the *evolution*
degree increases. Hold the degree-128 trajectory fixed and change only
the *measurement*: it gives 7.86, 7.40 and 7.20 mV. Both effects are
real; neither result shows that the limit is zero. Adding the fifteen
alternative closed-current patterns raises the finest switch-on RMS
to 7.86 mV, rather than improving it. Replacing the native sheet flux
by its finite-degree counterpart on the primary trajectory gives
5.90 mV overall but **9.40 mV** on the four closed ribbons. The sheet
is included in both flux measurements and in both energy integrals.
See :ref:`igrf-angular-work-control` for the independent volume check.

The **three withheld 250 km-wide closed circuits** give a different
answer. With one fixed degree-192 flux measurement their switch-on
RMS is 3.21, 3.27 and 3.37 mV as the evolution degree goes from 128
to 160 to 192. A separately constructed fixed observer gives 3.55,
3.58 and 3.65 mV: the absolute values differ but the trend agrees.
On the finest trajectory the signed results are +2.72, +0.82 and
−5.10 mV; the distant-longitude circuit moves farther from zero.
The two path quadratures differ by at most 0.000004 mV at switch-on,
but an independent toroidal-field integration changes an individual
circuit by up to 0.58 mV. These are measured sensitivities, not error
bounds. This is not an unresolved point a few metres from the sheet.

Adding the fifteen smooth closed-current patterns brings the broad
RMS to **1.56 mV** while worsening the sharp-circuit RMS. The matching
0.5–5 s broad-circuit imbalance goes from 3.46 to 3.79 mWb: improving
the initial rate does not imply that every interval improved. The
balanced potential and current refinement at the top of this page
follows up this result, keeping the physical measurement fixed.
Raising just the magnetic integration degree is not a demonstrated remedy.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/crossed-field-refinement-and-heldout-250km-current-space-20261119.png
   :alt: Twelve-circuit RMS falls when either magnetic solve or measurement is refined. On three distinct 250 km circuits, adding fifteen current patterns changes the signed flux rates by different amounts.

   Left: the free boundary potentials have degree 24 throughout.
   Right: both the solve and the flux measurement have degree 192;
   only the space of evolving currents changes. Zero is the exact
   induced target on these three closed circuits.

The measured currents, footprint and surface checks, ribbon and full
energy results for **each** history, including the controls that did
not improve, are indexed in
``crossed-poloidal-refinement-same-trajectory-scorecard-20261119.json``.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/fixed-circuit-voltage-and-independent-energy-on-the-native-boundary-step-20261119.png
   :alt: Signed voltage imbalance on twelve fixed circuits with finite versus directly integrated boundary scalar energy, alongside interval energy residuals in joules for the direct solve.

   Each pair on the left denotes the same oriented circuit; the zero line
   is Faraday closure. The right panel uses the 478-state direct-boundary
   trajectory, not the separately evolved degree-24 potential solution.

There is one physical experiment here. The state is first equilibrated
with a constant upper-boundary drive. At zero seconds that drive increases
by 20%; the lower-boundary law and its inputs do not change. A
*trajectory* is the computed magnetic state versus time in this experiment,
not a traced field line. A pattern count specifies how many spatial
directions can respond, not how many time steps were taken. Comparisons
use the same physical pre-step load: some evolve the same saved initial
state, while the closed-current trials below re-solve the equilibrium in
each enlarged space. Reconstructing fields on a saved trajectory does
not evolve it again. A state adjusted to test an equation at a fixed
magnetic rate is a diagnostic, not a trajectory.

The initial magnetic state does not visibly drift under the **unchanged**
load. Replaying it with the actual steady residual gives less than two
parts per billion of the driven initial rate on the original test spaces
and 3.32 parts per billion on both 54-pattern spaces, in the corresponding
magnetic-energy norm.
This is a numerical equilibrium on the tested spaces, not an exact
continuum solution. The initial Faraday error reported below concerns
the **right-hand rate after the upper load changes**. A continuous
magnetic field need not have a continuous time derivative. See
``coupled-unchanged-load-equilibrium-drift-and-startup-20261118.json`` and
``coupled-n052-n054-unchanged-load-and-drive-jump-control-20261118.json``
and ``coupled-transmitting-n054-unchanged-load-equilibrium-replay-20261118.json``.

The steady electric mapping was also tested **without using the evolution
matrix**. Evaluate the load at each endpoint and compare the two components
:math:`\mathbf E\cdot\partial_i\mathbf x` for the same field-line labels.
These are the voltage changes of the same infinitesimal circuit; Cartesian
electric components at distant footpoints need not be equal. On two separate
sampling rules and five equilibria (free potential degrees 8, 13 and 24,
with or without additional meridional currents), the area-weighted mismatch
away from the separator is below :math:`7\times10^{-8}` of the local
tangential field on all three connections. Here “away” means at least
250 km on the lower sphere from its footprint at the same apex longitude.
This is strong evidence for steady endpoint mapping in this controlled
case, not a test of the flux derivative after the drive changes, nor a
pointwise test at grazing. See
``steady-endpoint-covectors-all-finite-current-trials-a96-v256-20261119.json``.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/steady-electric-field-and-physical-endpoint-error-map-20261119.png
   :alt: Geographic lower-footpoint maps of the steady tangential electric field in mV/m and endpoint voltage-gradient mismatch in nV/m.

   One point represents each connected line: a lower foot on each
   upper-connected line and one of the two lower feet on a closed
   line. Gray is unsampled, not a claim of zero electric field.

This distinction can be tested on the **same physical circuit**, not
just in the energy norm. On the 119.65 km circuit, with the original
drive, the signed Faraday imbalance is −0.088 to −0.069 microvolts
across the four cap-current spaces below (all magnitudes below
0.09 microvolts). With the upper step introduced it is tens of
millivolts. The old magnetic rate was computed from the actual
steady residual, not set to zero. See
``coupled-broad-cap-fixed-ribbons-before-and-after-the-step-20261118.json``.

**What is actually resolved?** The sheet's integrated current, the
magnetic jump it supports, and voltages around fixed finite loops are
observables. A peak current density or field value a few metres from
an ideal zero-width sheet is not an acceptance target. The twelve
one-sided ribbons below stay 31--120 km from the sheet; a separate
ionospheric patch crosses its footprint. Neither is a point measurement
at the singularity. These are the closest distances found between the
whole ribbons and the separating surface in the three-dimensional gap;
the separately sampled distances along the boundary spheres are larger.
They are numerical searches, not exact lower bounds. See
``coupled-physical-ribbon-distance-to-separating-sheet-20261118.json``.

There is no sheet thickness in this model. A fixed integrated sheet
current can produce a finite magnetic jump even as its width tends
to zero. Conversely, a footprint field proportional to
:math:`\log(|x|/L)` need not have a finite point value, but the
integral of its square across a shrinking neighbourhood tends to zero.
The test is whether the jump, current, flux and work on fixed physical
regions converge, not whether the plotted peak stops increasing.

Two conditions at the fixed separating surface distinguish an allowed
singularity from an error. The jump in tangential magnetic field must
carry the integrated sheet current (Ampère's law), and tangential
electric field must match in the absence of a time-dependent magnetic
flux sheet (Faraday's law). A finite-energy logarithmic field does
not excuse a missing jump or a nonzero voltage around a resolved
circuit. Nor does finite energy justify interpreting the linearized
field arbitrarily close to a divergent ideal footprint.

The sheet current can change in time without violating electric
continuity. On a *fixed* surface, a changing finite magnetic jump makes
the magnetic **rate** jump; it does not put a delta function in that
rate. A jump in tangential electric field would put a delta function in
its curl. Faraday therefore allows different electric-field derivatives
on the two sides, not a finite tangential voltage drop across the sheet.
No microscopic sheet width or choice of a nearest sampling point enters
this argument. If an integrated current, voltage or energy on a fixed
physical region depends persistently on such a cutoff, that is relevant
even when the cutoff itself is below the model resolution.

A different singularity appeared in an older implementation: interpolating
one return-current streamfunction separately on adjacent charts gave it
a jump *along* the sphere. That jump is an unintended line current, not
the permitted field-aligned sheet. The active charts share scalar values.
For all 103 mixed current/potential patterns, their one-sided values and
derivatives along each chart join agree exactly in the evaluation;
the independent global harmonic potentials are already single-valued.
Across 384 longitudes and 17 heights along each separating leg, the two
Cartesian parameterizations of the sheet agree to within
:math:`4\times10^{-8}` m. This tests their agreement, not the absolute
accuracy of either field-line trace or the physical voltage equation.
See ``active-103-boundary-scalar-and-physical-interface-seam-continuity-20261119.json``.

**What explains the remaining discrepancy?** On a 250 km-wide bundle
whose whole support stays about 222 km from the sheet, the original
243-coordinate trajectory has a nonzero change of flux rate where
Faraday requires zero. The degree-192 magnetic volume-work integral
gives +25.23027 mV; a separate vector-potential integral around the
perimeter gives +25.23028 mV. They use the same reconstructed currents
and potentials, but not the same integral. Thus the discrepancy is
visible in the evolved magnetic field on a smooth, finite-width test.
It cannot be dismissed as a point value at the sheet. The independent
observer using the refined native toroidal and lower-sphere terms gives
+25.43 mV. A 250 km width specifies what is measured; it does not mean
that an arbitrary harmonic cutoff resolves that measurement.

Leave the sheet, logarithmic current, geometry and loads unchanged and
allow zero, one or five ordinary closed current patterns to evolve,
including their magnetic energy and their actual ionospheric returns.
With degree-192 reconstruction the switch-on RMS on **three 250 km
circuits not used in any solve** falls from 20.03 to 9.99 to 4.66 mV.
Their flux-change/voltage-integral imbalance over 0.5–5 s falls from
2.16 to 1.20 to 1.04 mWb. This is a change in the dynamics of the
resolved field, not a fit of those voltages. The original 243-coordinate
magnetic block is held fixed; the new current self and mutual terms
are assembled at the stated bandwidth. This is not a refinement of
all the unknowns to degree 192.

The direction of the time-integrated result was **reversed** at the
coarser matched degree 128 (9.70 to 13.12 mWb). At a *common* degree-192
observation rule the five-pattern solves at degrees 64, 128 and 192
give 53.93, 4.70 and 1.04 mWb on that same interval. This separates
changing the evolution from changing its measurement. It does not
bound the remaining error at 192 or on other paths. Neither adding
hand-picked loops nor stronger interface singularities is a general
remedy established by these results. See
``closed-circuit-field-energy-and-independent-flux-L192-20261119.json``
and ``closed-circuit-common-observation-L192-on-L192-20261119.json``
(also ``on-L64`` and ``on-L128``).

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/closed-current-refinement-on-three-250km-circuits-20261119.png
   :alt: Adding smooth currents reduces switch-on error at both bandwidths; the coarse and fine time-integrated errors have opposite trends.

   Both panels use the same three unused circuits. Each curve matches
   the bandwidth of the added magnetic couplings and their observation;
   neither curve is an uncertainty bound. The right panel compares
   an actual change of flux to the voltage integrated over that interval.

At four times on the degree-192 five-pattern trajectory, the 52 finite current
patches (48 lower, four upper) give maximum imbalances of 0.00020 A and
0.000000020 A respectively; their largest edge currents are 1,151 A
and 44.8 A. This includes the integrated separating sheet and the
new currents, measured independently of their surface returns.
It tests current continuity, not magnetic flux evolution. See
``closed-circuit-physical-current-both-boundaries-on-L192-20261119.json``.
The independent magnetic-energy rate on this trajectory falls short of
the 95.53 MW switch-on input by 641, 315 and 155 kW at degrees 48, 96
and 192. Over 0.5–5 s the corresponding deficits are 1.772, 0.879 and
0.436 MJ. These are full **finite-band** fields, including all mixed
terms and the lower ball, not bounds on the omitted magnetic energy.
See ``closed-circuit-248-energy-and-boundary-Faraday-on-L192-20261119.json``.

At 384 longitudes on **both** ionospheric footprints the largest
sampled tangential electric jump over the four states is 0.39 nV/m.
The largest mismatch between the normal surface-current jump and
the incoming sheet current is 1.65 microamperes/metre, compared with
a largest required jump of 1.98 milliamperes/metre. These maxima need
not occur at the same point. Removing all five extra circuits and
re-solving barely changes these numbers, although it changes the broad
ribbon errors substantially. This tests the limiting traces at the
footprint, not the pointwise volume field all along the sheet. See
``closed-circuit-248-both-legs-footprint-transmission-20261119.json``.

**Is this just the abrupt start?** Repeat the calculation
from each actual equilibrium with the same final upper drive, rising
over five seconds as :math:`3s^2-2s^3`, :math:`s=t/(5\,\mathrm{s})`.
The drive has zero slope at both ends. An independent time propagation
first replays the step trajectories to within :math:`6\times10^{-14}`
in relative magnetic-state norm at degree 128. The ramp removes the
induced imbalance at the initial instant. At degree 192, the RMS defect
at five seconds on the three untouched 250 km circuits changes little
(0.310, 0.286, 0.305 mV for zero, one and five extra currents).
During 5–20 s, when the drive is constant again, their integrated RMS
defects are 2.13, 1.32 and 0.99 mWb. Thus a discontinuity in time is
not necessary for a dynamic discrepancy. This is a forcing control,
not a proposal to smooth input data. See
``closed-circuit-smooth-five-second-drive-L192-observed-L192-20261119.json``.

**What can surface Faraday diagnose?** Take four oriented ribbons
around an apex-radius/longitude rectangle entirely within one
connectivity region. Each shared field-line side occurs twice with
opposite orientation. Thus the sum of their Faraday defects must equal
the difference of the defects on the two endpoint patches. This
identity checks orientation and independent normal-flux integration;
it does not set any of the six defects to zero.

For six rectangles on the 248-coordinate trajectory the identity
holds at switch-on to within 0.02 nanovolts at degree 192 and path
order 64. But on the first closed rectangle the four individual edge
defects have an RMS of 13.68 mV; their signed mean is only 0.41 mV
in magnitude. A voltage difference between field lines can telescope
around the rectangle while remaining wrong on each ribbon. This
rules out using just the **difference** of the two boundary curls to
explain these errors. It does not rule out boundary-potential error or
unresolved magnetic fields: the four sharp edges are more sensitive to
observation bandwidth and path quadrature than the broad circuits.
See ``closed-circuit-four-ribbon-boundary-closure-L192-q64-20261119.json``.

At switch-on this ambiguity can be narrowed further. Keep the actual
current and sheet rates and replace their *total* normal-field
increments on the two spheres by the independent targets (zero below;
the imposed rotation of the IGRF above). The required source-free
magnetic correction and its flux through each ribbon are then fixed.
On the three 250 km circuits the switch-on RMS changes from 4.66 to
6.16 mV at degree 192 and from 4.68 to 6.30 mV at degree 128.
This is a diagnostic, not an evolution step. In the observed band,
wrong boundary normal rates **alone** cannot explain the residual at
these fixed current rates. The remaining possibilities include the
current response and the magnetic field reconstructed from it. This
does not establish inconsistency of the continuous equations. See
``closed-circuit-three-wide-heldouts-with-independent-boundary-normals-L192-20261119.json``.

Re-solving the **current rates together with** the potential changes
the answer. Use the same switch-on drive and observe the same circuits
at degree 192. Replacing the free boundary harmonic band through
degree 8 by the analytic normal-rate increments through degree 96 and
re-solving the magnetic work equations reduces the three-circuit RMS
from 20.03 to 7.91 mV without the five new currents, and from 4.66
to 3.12 mV with them. The degree-eight calculation replays all three
original switch-on residuals within 0.000001 mV. The intermediate
results are not monotone. This supports a coupled current/potential
representation error at switch-on; it is not a time evolution with
degree-96 free boundaries. See
``closed-circuit-current-and-two-normal-startup-wider-band-response-20261119.json``.

In the corresponding **time evolutions**, both magnetic boundary
potentials remain free after switch-on. At each degree re-solve the
steady load and then apply the same 20% step. The sheet, logarithmic
profile, three unused 250 km circuits and degree-192 magnetic
observation rule are unchanged. Adding five ordinary closed current
patterns improves the switch-on RMS at every tested boundary degree;
raising the potential degree with those currents held fixed does not
give monotone convergence:

================  ==================  ==================  ======================
Free degree       No added FAC (mV)   Five added (mV)     Five, 0.5–5 s (mWb)
================  ==================  ==================  ======================
8                 20.03               4.66                1.04
13                12.51               3.78                1.08
18                11.18               4.56                1.31
24                12.29               4.85                1.32
================  ==================  ==================  ======================

The first two results measure the *induced* instantaneous imbalance;
the last compares endpoint flux change with integrated voltage.
The unchanged-load magnetic rate is below :math:`10^{-10}` of the
driven rate in the five-current trials. At degree 24, the 52
independent patch tests still balance to within 0.00020 A below and
0.000000020 A above over the four states, against edge currents up
to 1,151 A and 44.8 A. Current continuity is not sufficient to
establish Faraday on the three circuits. See
``free-boundary-degree-and-closed-current-history-comparison-20261119.json``
and ``free-boundary-L024-physical-patch-current-and-voltage-20261119.json``.

Nor is global energy sensitive to every circuit. At boundary degree 8,
subtract the two switch-on rate *fields* with zero and five added
currents in a common magnetic norm. Their difference is only seven
parts per million of the original rate, yet changes the signed voltages
on the three quiet circuits by 16.12 mV RMS. This is not the difference
of two energies, or a relative error divided by a zero target. See
``wide-ribbon-and-global-startup-field-change-in-one-metric-20261119.json``.

Two controls show why **more current patterns** or **one common low
cutoff** is not by itself a remedy:

* Add smooth closed currents with meridional ionospheric returns. One
  combination of old and new fields nearly cancels. With the old
  self energy held fixed and new self/mutual terms at degree 32, its
  normalized magnetic energy is **−0.0001742**, which is impossible.
  Reconstruct *the very same combination* on one field rule, add the
  fields and then square: the energy is **+0.0007441** at degree 32
  and **+0.0009666** at 64. The mixed assembly is inconsistent on
  this direction; this is not a negative-energy mode of the physical
  model or an explanation of every ribbon error.
* Two of the original potential patterns were deliberately constructed
  in degrees 49–80 and 81–192. A degree-48 field energy cannot resolve
  them, even before adding a single new current. Two independent
  combinations of the original patterns have effectively zero energy
  through 48, but measurable poloidal and lower-ball energy by 64.
  Green's identity for the two specified solid-harmonic patterns gives
  a sharper control: degree 64 captures 30.19% and zero of their
  respective energies. The reconstructed native traces reproduce these
  fractions; neither pattern carries a FAC.
  Admitting only the optional potential patterns whose declared bands
  are covered makes the degree-64, free-degree-13 solve possible while
  retaining the FAC and sheet space. It **does not** restore Faraday:
  on the three unused circuits the startup RMS is 226 mV without the
  extra meridional currents and 156 mV with all fifteen, at a common
  degree-64 observation. These are low-band controls, not replacements
  for the finer trajectories above. No eigenvalue shift or artificial
  sheet width is used.

See ``meridional-current-mixed-energy-cancellation-witnesses-20261119.json``,
``original-field-energy-missing-at-low-cutoff-observed64-20261119.json``,
``declared-potential-bands-exact-solid-harmonic-control-20261119.json``
and ``declared-bands-balanced-evolution-B64-D13-observed64-20261119.json``.

**Which change actually moved the wide-circuit result?** Keep the same
478 unknowns (83 original fields, five closed currents and two free
degree-13 boundary potentials), equilibrium, 20% step and boundary
loads. Change only the rule for calculating magnetic energy. Then
measure *both* trajectories with *both* magnetic-flux observers.
At switch-on the lower load has not changed; the induced electric
circulation on these closed circuits is zero. The entries are RMS
induced flux rates on the same three unused 250 km circuits, in mV:

==========================  ==================  ==================
Magnetic energy in solve    Original observer   New field observer
==========================  ==================  ==================
Original                    3.78                3.64
Common field through 128    261.30              261.42
==========================  ==================  ==================

The new calculation retains the boundary scalar fields through degree
192. The table distinguishes changing the **evolved rate** from changing
how that rate is measured. It does *not* identify the more accurate
energy rule by choosing the smaller ribbon residual.

There is an exact way to locate the change. Let :math:`H_i u_i=f`
give the two induced magnetic rates for the same forcing, and let
:math:`F` measure the three original ribbon fluxes. If
:math:`H_1^T Z=F^T`, then
:math:`F(u_1-u_0)=Z^T(H_0-H_1)u_0`. The signed changes on the
three circuits are +45.56, +222.46 and +394.21 mV. The original
83-by-83 block alone contributes +45.43, +223.08 and +394.21 mV;
this includes fields from currents **and** their boundary potentials.
Its antisymmetric part contributes less than 0.00004 mV on these
probes. The five added currents, free harmonic potentials and choice
of observer do not explain this particular change. The steady state
was identical, not chosen anew to improve the result.

**Can unresolved scales matter even if we never plot their peak?**
Yes, if the model evolves a field whose magnetic energy they carry.
Two of the original fields isolate the question: each has a scalar
potential on just one boundary, with zero FAC, zero sheet current and
zero potential on the other boundary. Measure its angular variance
(subtract the arbitrary constant) directly on the sphere, then subtract
the variance accounted for by harmonics through degree :math:`L`.
The remainder is nonnegative power in degrees :math:`\ell>L`.
Each unit of that power costs at least :math:`R(L+1)` in the upper
magnetic norm, or :math:`a(L+1)(L+2)/(2L+3)` in the lower norm
including the ball. These are lower bounds, not guesses about a
microscopic current profile.

For the lower pattern the energy **omitted** above degree 192 is at
least 39.31 times the retained energy; for the upper pattern it is
at least 1.28 times the retained energy. Two direct quadratures and
a separate 768-longitude harmonic projection agree on these bounds.
Combining the remaining variance with the angular gradient gives an
upper bound as well. Using measured coefficients through 256, the
energy intervals are 0.756–1.122 (lower) and 0.750–1.124 (upper)
times the older native energy. That rule is *compatible* with the
bounds; the degree-192 energy is excluded on both fields. This does
not attribute the entire driven discrepancy to those two fields.
It calls for retaining the actual boundary energy and its mutual
terms, not resolving every plotted field at metre spacing.
See ``independent-surface-spectra-gauge-free-energy-bounds-through256-20261119.json``
and ``six-physical-potential-fields-analytic-band-and-native-work-20261119.json``.

**Is that potential energy what moved the three circuits?** Mostly not.
Take the *same* switch-on rate and the three magnetic fields that measure
the sensitivity of those circuits. Recompute their mutual magnetic work
directly, separating the two boundary potentials from the toroidal
magnetic field produced by volume and sheet currents. The corrections
to a degree-128 harmonic evaluation are as follows (signed mV):

========================  ============  ============  =================
Contribution              Inner east    Outer west    Distant longitude
========================  ============  ============  =================
Lower potential self             −3.58         +3.07              −9.37
Upper potential self             −0.52         −0.26              −2.60
Toroidal current field          +55.95       +222.39            +418.86
========================  ============  ============  =================

Here the toroidal field is recovered by solving the surface Poisson
equation on each shell with the actual current measures. The remaining
poloidal and mutual terms change these three works by less than 0.5 mV
when their harmonic cutoff increases from 128 to 192. This localizes the
dominant change on these three fields; it is not a bound for other fields
or an independent validation of the shell solve. With the same 478
unknowns and the same flux observer, refining the shell calculation
from 32 to 48 meridional intervals and longitude orders changes the
switch-on residual from **316.1 to 20.5 mV** and the 0.5--5 s integrated
residual from **536.6 to 34.6 mWb** (RMS on the three unused circuits).
Radial and integration rules changed as well. Two rules do not give an
error bound; the original 3.78 mV result is not a reference solution.
See ``which-physical-energy-takes-the-ribbon-work-k48-through192-20261119.json``
and ``physical-shell48-scalar192-poloidal128-free13-20261119.json``.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/boundary-energy-bounds-and-same-circuit-evolution-20261119.png
   :alt: Energy retained for two boundary potentials, and the switch-on Faraday residual on three fixed circuits for four magnetic energy rules.

   An energy error on a single field and a flux error on an evolved
   trajectory answer different questions. The left panel uses bounds from
   the scalar fields themselves. The right uses four separate evolutions
   with the same equilibrium, forcing, unknowns and observing circuits.

**Where did the change between the two shell rules come from?**
The original shell intervals were cut at the support edges of ten
current bundles. Those cuts are appropriate for the bundles but leave
the interval from the ionosphere to the lowest edge, **1,380.28 km**,
unsplit. The original FACs and their magnetic fields traverse the
entire interval. Change only the radial quadrature there from three
points to five; fix all source fields, angular quadrature, geometry and
probes. No radial interpolation is used in this comparison:

===============================  ============  ============  =================
Signed work change (mV)          Inner east    Outer west    Distant longitude
===============================  ============  ============  =================
Two full original assemblies           +97.90       +215.46            +464.69
Lowest radial interval alone           +98.22       +215.79            +464.72
  Closed-log terms                     +12.59         +7.85             −31.28
  All other terms                      +85.63       +207.94            +496.00
===============================  ============  ============  =================

Repeating the isolation on the other angular grid changes no entry of
the second row by 0.001 mV. On the distant circuit, the distributed
current contributes +596.12 mV, the sheet contributes −5.30 mV and
their mutual magnetic field contributes −126.09 mV. These are changes
in *bilinear magnetic work on fixed fields*, not three voltage drops
along one trajectory. The charge means of the separately measured
parts cancel in the physical current. This isolates why one refinement
moved the dynamics so much; it does not identify all the remaining
Faraday error. The replacement rule assigns integration points over
the entire gap in apex angle while retaining splits at actual apices.
Its first rule uses 23 points in the lowest interval and 104 in total;
the old five-point-per-interval rule used five there and 105 in total.
The next rule uses 38 there and 162 in total. These are changes in where
the same magnetic fields are integrated, not additional FAC states.
No field-line tracing, load law, trial unknown or sheet width is changed.
See ``exact-cause-of-native-toroidal-work-change-first-panel-20261119.json``.

The two indented rows partition the lowest interval's work, including
both directions of every mutual term. The largest individual change on
**each** probe is the pairing of the regular closed current in the test
field with the bounded upper-connected current in the rate field:
+216.37, +335.76 and +621.58 mV. The logarithmic enrichment includes its
polynomial counterterm; it is measurable but does not cause this integration
failure. This is not the result of removing it and re-solving the dynamics.
See ``does-the-closed-log-current-explain-the-identified-magnetic-work-error-20261119.json``.

**Does a better measurement rescue the old trajectory?** On the twelve
original ribbons, integrate the two boundary voltages and reconstruct
the complete magnetic flux separately. For the 478-coordinate evolution
using the old five-point radial panels, the largest pre-step imbalance
is 0.31 microvolts or less. Immediately after the drive step, the four
closed ribbons have a 69.66 mV RMS imbalance: their boundary voltage
did not change, but their reconstructed flux rate did. Refining the
poloidal sheet integral changes no induced voltage by more than
0.007 mV. Refining the toroidal flux observation changes individual
voltages by up to 8.07 mV, and increasing the volume poloidal degree
from 96 to 128 changes them by up to 7.00 mV. These are measured changes,
not error bounds. The finite-interval residuals also remain nonzero.
This is the **baseline** for the repaired evolution, not its result.
See ``independent-twelve-ribbon-Faraday-old-radial-D13-refined-20261119.json``.

**What changed when the dynamics were actually re-solved?** Keep the
478 unknowns, boundary laws and step, radial endpoints, physical sheets,
logarithmic FAC, degree-128 poloidal field and degree-192 scalar tail fixed.
Only redistribute the radial quadrature of the toroidal current energy.
Use identical instruments before and after the re-solve: compare boundary
voltage with magnetic flux rate at switch-on and with the actual flux
change over each finite interval. Across all twelve sharp ribbons, the
0.5--5 s imbalance falls from 103.52 to 10.40 mWb RMS. The worst
remaining switch-on imbalance is 40.99 mV on an upper-connected ribbon.
On the corrected trajectory, changing the poloidal observing degree
from 96 to 128 changes an individual induced voltage by as much as
4.34 mV. These differences are not error bounds.
For scale, the eight upper-connected ribbons have 46.25 V RMS applied
voltage change and 0.02061 V RMS imbalance. One weakly driven ribbon,
however, misses 0.0410 V out of 0.6770 V. The four closed ribbons have
zero applied voltage change at switch-on; a percentage of that change
is undefined.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/radial-integration-repair-on-fixed-physical-circuits-20261119.png
   :alt: Old and redistributed radial quadrature in the 478-coordinate evolution, comparing Faraday residuals on broad held-out, closed, and upper-connected circuits.

   Left: the instantaneous jump in the input changes the magnetic rate,
   not the magnetic field. Right: independent flux and voltage integrals
   on the same finite interval. The three broad test currents were not
   used to evolve the solution. The sharp ribbons' closest sampled points
   are about 31--120 km from the separating sheet.

These checks use the same state, not selected results from different
histories. For example, 96 interior contours give a maximum Ampère
imbalance of 0.00444 A (largest enclosed current 1,151 A); in 48 lower
patches the maximum current imbalance is 0.00120 A. Four independent
interior spheres also recover all three current components: through
degree 80 the largest relative Ampère error on the driven rates is
below :math:`4\times10^{-7}`. Replaying energy with the same magnetic
integration as the solve is a useful accounting test but does **not**
bound the remaining uncertainty in physical energy. See
``same-478-or-493-unknowns-only-radial-quadrature-changed-global48-local4-20261119.json``,
``independent-twelve-ribbon-Faraday-balanced48-D13-refined-20261119.json``,
``independent-three-dimensional-interior-equations-balanced48-D13-20261119.json``,
and ``physical-energy-closure-balanced48-m0-20261119.json``.

**Is the ribbon identity itself wrong?** A separate switch-on experiment
has a known answer in the *actual* trial space. Start with zero perturbation
and impose the same rigid rotation on both boundaries (a wind below and
an incident electric field above). Everywhere in the gap,
:math:`\mathbf E=-(\boldsymbol\omega\times\mathbf x)\times\mathbf B_0`.
Its Faraday rate is a current-free rotation of the degree-13 IGRF. There
is no volume or separating-sheet current rate in this exact solution;
the horizontal ionospheric surface-current rate need not vanish. This
is an exact **initial rate**, not the subsequent resistive evolution or
the original upper-only experiment. Measure the two boundary loads from
the physical fields, not by applying the evolution matrix to the answer.

For three independent rotation axes, the analytic rate and boundary
voltage close the twelve ribbons to 0.0029--0.0065 mV RMS. On the fitted
curves the small residual itself is explained: independently integrating
the known electric field along the actual legs reduces it below
:math:`10^{-8}` mV RMS. The fitted curves are not mathematically exact
field lines. The *solved* rates, however, give 6.43--28.98 mV RMS on
the same circuits (voltage signals 146--1,123 V RMS). Adding fifteen
ordinary closed FAC directions barely changes that result. For an exact
rate already in the trial space, missing solution modes alone cannot
explain a failure of its work equations.

For the worst energy-normalized mixed test direction (the original
startup pattern), integration by parts separates three possible errors.
The divergence-free surface-current work agrees with its independently
integrated scalar magnetic work to :math:`3\times10^{-15}`. At endpoint
quadrature orders 144 and 208 the gradient-current work agrees with the
direct transported FAC and sheet-endpoint flux to :math:`9\times10^{-11}`.
The remaining :math:`1.0\times10^{-6}` to :math:`3.34\times10^{-6}`
normalized discrepancy is in the **current-generated poloidal magnetic
work versus transported endpoint work**. These are row errors divided
by both physical magnetic norms, not voltage percentages. This locates
a mismatch in an exactly representable problem without deleting a test
direction or fitting a correction.
See ``independently-forced-exact-three-axis-rotation-balanced48-D13-20261119.json``,
``exact-rotation-mixed-work-localization-and-ideal-leg-voltage-20261119.json``
and ``exact-rotation-work-return-versus-transported-FAC-q208-20261119.json``.

The current contribution can be checked without fitting a radial profile.
Integrate the two harmonic Green kernels along each oriented current
tube; the source element is its conserved current times the actual
Cartesian line element. This change of integration order also applies to
the sheet. It requires neither a sheet width nor a division by the
radial field at a turning line. On the worst original rotation test,
two direct rules reduce the current-work defect below
:math:`8\times10^{-11}` in the same normalization. Accounting for
the actual ideal electric work along the fitted curves closes the finer
integration-by-parts check to :math:`10^{-12}`. See
``two-poloidal-boundary-traces-from-actual-tubes-q160-20261119.json``.

This is not just a smaller matrix residual. Using both corrected normal
traces for **all 103 current patterns**, the 478- and 493-coordinate
rotation solves give less than 0.007 mV RMS on the twelve independent
ribbons for every rotation axis. For this control, all mutual energies
of the changed normal-potential field are updated; the complementary
current field with zero normal traces is held fixed. On a rotation the
exact rate of that complementary field is zero. In the original upper-only
step it is not zero. Repeating the latter with just the same change gives
18.77 rather than 17.72 mV RMS at switch-on on the 478-coordinate
trajectory, measured with the frozen ribbon observer. Thus the magnetic
boundary coupling was inaccurate, but its repair is **not** evidence
that the upper-only case has converged. See
``exact-rotation-with-direct-tube-normal-work-angle64-20261119.json``
and ``independent-twelve-ribbon-Faraday-direct-normal-sector-control-20261119.json``.

**Does the remaining voltage change in the solve or in the measurement?**
For the upper-only step, reconstruct the interior poloidal field through
degree 13 from the curved volume and sheet currents. Include its energy
and mutual terms with the two boundary potentials. Keep higher degrees,
the boundary laws and all 478 unknowns fixed. The two integration rules
refine both the energy radii and the quadrature of the current sources.
Each reproduces the independently computed normal field on both spheres
before it is used to evolve the state. Cross the two re-solved histories
with the two rules for measuring the flux on the same twelve loops:

.. list-table:: Switch-on Faraday imbalance (mV RMS)
   :header-rows: 1

   * - Interior energy used to evolve the state
     - Coarser flux measurement
     - Finer flux measurement
   * - Coarser
     - 38.490
     - 38.490
   * - Finer
     - 19.428
     - 19.409

The corresponding 0.5--5 s imbalances, using the finer measurement,
are 43.97 and 26.86 mWb. Thus the change comes predominantly from how
the magnetic state evolves, not from reading the flux off a fixed state.
Adding fifteen ordinary closed-current directions at the finer rule gives
21.66 mV, not a further reduction. Neither the two radial orders nor the
extra current directions establish the remaining error bound. The circuit,
boundary, current and energy measurements for each history are recorded in
``crossed-Faraday-current-and-energy-on-the-same-upper-step-after-volume-repair-20261119.json``.

**Which radial integral matters?** Cross the source quadrature and the
energy radii in both directions. At fixed coarse or fine energy radii,
changing the current-source sampling moves the signed switch-on voltages
by only 0.005 mV RMS. At fixed fine source sampling, changing the energy
radii moves them by 38.05 mV RMS. This compares differences on each
circuit, not differences between two RMS magnitudes.

There is an independent way to compute this energy. The harmonic field
matching the two boundary-normal fields is orthogonal to the zero-normal
remainder; Green's identity gives its exact energy in the gap and lower
ball. For each remaining harmonic, write :math:`N=l(l+1)`,
:math:`F=r^2 B_r/N` and :math:`F'=r B_{\rm CF}`. Interpolate the single
flux :math:`F` and its physical slope between the sampled radii. Both
magnetic components then belong to the same solenoidal field. Its radial
energy integral is :math:`N\|Y\|^2\int[(F')^2+N F^2/r^2]dr`. All
current, sheet and potential mutuals remain; there is no change of load,
trial space or field-line geometry. Computing the potential analytically
alone reduces the radial sensitivity to 6.28 mV; using the consistent
flux for the remaining field reduces it to 0.30 mV.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/signed-physical-ribbon-convergence-with-orthogonal-current-energy-20261119.png
   :alt: Signed coarse versus fine switch-on voltages on twelve physical circuits: the spread about equality falls from 38.05 mV RMS to 0.30 mV, but several voltages stay well away from zero.

   Both axes give the Faraday imbalance on the same oriented circuit.
   The diagonal means the two resolutions agree; only the origin means
   they both satisfy the physical circuit equation. The 478 unknowns and
   both boundary laws are unchanged.

On the finer trajectory the switch-on RMS is 9.13 mV on four conjugate
ribbons and 22.08 mV on eight upper-connected ribbons. Over 0.5--5 s
the twelve-loop RMS is 10.48 mWb. The same trajectory balances Ampère
on 96 contours to within 0.0042 A (up to 1,151 A enclosed). Comparing
the curl of the reconstructed poloidal field with independently
transported currents gives a 0.46% relative mismatch in the rates
through degree 13 on four radii. The reconstructed field is solenoidal
by construction; that identity is not an independent current test.
Two field-energy integrations on the coarser radii disagree with the
integrated boundary work by :math:`4.1\times10^{-6}` (direct) and
:math:`7.1\times10^{-9}` (analytic potential plus flux), relative to
the norm of the three net-work intervals. Neither controls a shared
truncated angular sector. Crossing magnetic bands 96/128, free-potential
degrees 8/13/24 and zero/fifteen additional meridional FACs also leaves
a nonzero switch-on voltage. Signed results, steady drift, interval
errors, boundary currents and footprint jumps are in
``balanced-evolution-with-physical-poloidal-flux-and-independent-boundary-current-energy-20261119.json``.

This also separates current validation from flux validation. For example,
on the degree-128 trajectory with fifteen *additional* meridional current
patterns, the worst interior Ampère imbalance on 96 fixed contours falls
from 0.065 to 0.037 to 0.013 A with three independent measurement rules
(maximum enclosed current about 1,152 A). That is not evidence that
Faraday passes on those circuits, nor that all footprint jumps vanish.
See ``identical-steady-drive-and-space-which-magnetic-block-changes-Faraday-shell32-20261119.json``,
``original83-ribbon-sensitive-magnetic-work-probes-shell32-20261119.json``
and ``interior-Ampere-and-footprints-spectral128-measured64-20261119.json``.

An **independent compatibility check** uses no FAC or sheet basis.
Lift the upper drive increment into the gap as
:math:`-h(r)\,\Delta\mathbf v\times\mathbf B_0`, with :math:`h(a)=0`
and :math:`h(R)=1`. This is ideal even at grazing. Its negative curl
gives the required normal rates on both spheres (largest measured
difference :math:`3.3\times10^{-8}` pT/s versus an upper signal of
11.27 pT/s). Adding smooth ideal fields that vanish on the boundaries
reduces the squared magnetic-rate norm from 9.60 to 7.17 MJ/s².
This supplies a trial upper bound for the minimum of the curl norm;
the harmonic field of the two prescribed normals gives a lower bound
of 0.244 MJ/s². The independently reconstructed degree-eight,
five-current response gives 6.50 MJ/s² with the native toroidal and
boundary-scalar energy terms. It lies inside a **wide** interval:
the boundary rates and ideality are compatible at this instant, but
the force-free solution and its circuit voltages are not certified by
that comparison. See ``independent-ideal-electric-switch-on-bounds-20261119.json``.

.. _igrf-angular-work-control:

Which angular refinement changes the switch?
--------------------------------------------

Write :math:`u_L=\dot x(0^+)-\dot x(0^-)` for a magnetic evolution
through degree :math:`L`, and :math:`H_L` for its magnetic-energy matrix.
The load change is identical in the two solves, so

.. math::

   H_{128}(u_{128}-u_{96})=-(H_{128}-H_{96})u_{96}.

The right-hand side can be measured without subtracting the solve
matrices: transport the FAC and both sheet currents of the switch rate,
integrate their degrees 97–128 in the gap and lower ball, add the mutual
work with both surface potentials, and return the work to every retained
test coordinate. The resulting change in the twelve signed voltages
matches the **observed 2.830 mV RMS change** to within 0.000002 mV RMS.
This checks the magnitude, sign and coordinates of this part of the
work operator. It does not make either history satisfy Faraday exactly.

Applied to degrees 129–192 at the degree-128 rate, the same calculation
predicts 8.43 → 7.64 mV RMS on the unchanged degree-128 flux observer.
This is a **first-order change of the rate** using the old inverse,
not itself a re-solve. The subsequent degree-192 re-solve gives 7.645 mV
on precisely that degree-128 observer and 6.877 mV on the degree-192
observer, both with degree-13 free potentials. No load parameter changed.
See ``independently-returned-high-poloidal-current-and-scalar-work-on-two-switch-rates-20261119.json``.

The added magnetic work has two independent evaluations. One integrates
the squared physical field in the gap and regular lower ball. The other
integrates each transported current against the radial Green function,
including its mutual work with the two magnetic potentials. The three
band matrices agree within :math:`5.2\times10^{-12}` in scaled relative
norm. On the degree-192/24 trajectory, independently resampling the
current on four interior IGRF spheres agrees with the radial representation
within :math:`1.4\times10^{-7}` relative (by band, over the four spheres).
The finite-slab identity
:math:`[r B_{\rm CF}]-\int B_r\,dr=\int r j_{\rm DF}\,dr`
in the code's nondimensional units closes within
:math:`3.2\times10^{-13}` relative for the *represented* high-band
currents. The first comparison tests current transport; the second tests
the radial magnetic inversion. Neither tests the electric line integral.

The two boundary potential spaces can also be varied independently.
With identical current coordinates throughout, the switch-on RMS is
10.60 mV with both potential degrees 13; 8.43 mV with only the lower
raised to 24; 10.37 mV with only the upper raised; and 7.86 mV with
both raised. The signs on individual circuits and the 0.5–5 s integral
do not all improve. The 10.60 mV control omits one older potential
pattern in **all four** cells. This is why it is not the 8.43 mV
degree-13 entry in the opening table. Undoing the pattern's recorded
mixing with the old basis cancels its FAC to roundoff. Within the
measured band through 192, 35.8% of its magnetic energy lies above
degree 13 but less than :math:`2\times10^{-22}` above degree 24:
it is a useful independent direction in the coarse model and already
represented in the finer one. See
``separate-lower-and-upper-potential-refinement-on-the-same-current-space-20261119.json``
and ``physical-content-of-the-replaced-degree24-potential-donor-20261119.json``.

Earlier controlled comparisons
------------------------------

Across the nested 33-, 36- and 37-pattern solves,
the first lower-sphere Faraday error through degree 80 falls from 4.52%
to 1.92% to **0.43%** of the actual RMS magnetic change in 0--0.5 s.
The worst full ribbon defect over 0.5--5 s instead changes from 36.06
to 34.51 to 34.88 mWb at the same observation rule (native potential
and sheet terms, remaining current-field degree 80). This is evidence
for better boundary evolution, not convergence of every observable.
See ``coupled-spatially-nested-three-history-physical-scorecard-20261118.json``.

The integration points are not the spatial unknowns. Across 384 apex
longitudes and both legs, the median distance to the first *knot* is
0.288 km on the closed side and 0.613 km on the upper-connected side.
The closest point of a 24-point Gauss rule inside that same panel is
typically 0.69 and 1.48 **metres**, respectively. In the middle of the
charts the median knot intervals are 30 and 48 km. These are distances
between points on the lower sphere, not estimates of sheet thickness or
independent resolving power. See
``coupled-igrf-physical-knot-and-quadrature-spacing-at-footprint-20261118.json``.

One closed ribbon illustrates why a resolved-scale test still matters.
Its nearest approach to the separating sheet is **114.6 km**. Both of
its electric arcs are on the ionosphere: at switch-on neither the local
load nor the magnetic state has changed, so the *induced* circulation
is zero. On the 36-pattern trajectory the independently reconstructed
flux rate there is nevertheless **+34.2 mV** (degree 192). Across all
twelve ribbons the RMS induced defect is only 0.057% of the larger of
the RMS magnetic rate and signed electric circulation. That small
global number does not remove a spurious signal on a quiet loop.
Under the unchanged pre-step load, the same twelve circulations have
an RMS of 0.119 microvolts. These are tests of different equations at
different sides of the step, not competing estimates of one error.
See ``coupled-common-steady-and-step-scale-of-native-ribbon-defects-20261118.json``.

Changing only how we *observe* the magnetic field on that 36-pattern
trajectory reduces the largest 0.5--5 s ribbon defect from 34.51 mWb
at degree 80 to 21.29 mWb at degree 192. On the 33-pattern parent the
corresponding degree-80/192/256 values are 36.06/22.84/22.31 mWb,
whereas the largest instantaneous startup defect stays near 60 mV.
Observation bandwidth explains part of the interval discrepancy, not
the persistent startup signal. See
``coupled-native-full-ribbon-spectrum-n036-L192-20261118.json`` and
``coupled-native-full-ribbon-spectrum-n033-L256-20261118.json``.

The 33-pattern parent also fails an equation **entirely within its native
regular current space**. Use a broad closed FAC bundle with unit integrated
current on one leg, its required curl-free ionospheric return, and no free
potential, logarithm or separating-sheet test amplitude. The meridional
profile :math:`t^2(1-t)^4` is degree six in normalized apex radius;
the longitude window is degree two. Less than 0.0004% of the transported
test current is in the last 5% of the apex range next to the separator.
Yet its largest startup work defect over six longitudes is **27.94 mV**,
with an electric term below 0.000056 mV. This is not a claim about
the pointwise location of the error: magnetic induction is nonlocal.
It establishes that the reduced dynamics misses an equation for broad
currents, independently of the observation of a sharp loop.

This test can be repeated on the 36- and 37-pattern solutions without
reconstructing a field near the sheet. By magnetic reciprocity the
four new boundary-potential patterns pair with the **two normal fields**
of each regular test current. Reconstruct those normals from the
transported current and its upper image. Over eighteen broad tests
the RMS startup defect changes from **26.29 to 24.95 to 16.69 mV**
(additional mixed term observed through degree 96). The worst individual
test first worsens, from 42.26 to 46.34 mV, then falls to 31.68 mV.
Doubling source and radial quadrature reproduces the common degree-48
comparison. At degree 256 the 37-pattern RMS is **16.6934 mV**, versus
16.6938 mV at degree 96. Observing this mixed term more finely does
not explain the remaining error. See
``coupled-broad-closed-current-work-on-three-trajectories-L256-20261118.json``.

What if those currents can actually respond? Add the full 15-dimensional
span of the broad bundles to the ODE, allowing *all* earlier currents,
sheets and potentials to adjust. Across three fixed lower-ionosphere
tests the startup RMS changes from 58.59 to 58.48 mV. Their weighted
areas are 73,721--117,950 square kilometres. On the smallest area
the signed imbalance is equivalent to **−0.970 pT/s** at switch-on
and **−0.120 pT** integrated over the first half-second. These are
averages of the Faraday defect, not errors against an observed magnetic
field. Crucially, the same patch sees only **+0.0034 pT/s** at switch-on
when the equation is restricted to spherical-harmonic degrees 1--80.
The global lower-sphere RMS in that band is **0.00763 pT/s**; the
37-pattern parent gives 0.00770 pT/s in both the work-moment and
independent physical field evaluations. A large patch can have a sharp
edge. Neither its area nor the missing spectral contribution identifies
a metre-scale physical layer. The histories differ little on the later
patch intervals either. The current self energy here uses a degree-96
magnetic reconstruction; changing its resolution and that of the mixed
potential energy barely changes the startup result. See
``coupled-resolved-patch-Faraday-in-field-units-20261118.json`` and
``coupled-balanced-scale-resolved-lower-Faraday-at-startup-20261118.json``.

On the 52-pattern trajectory, independent magnetic and electric fields
through degree 80 give an RMS lower-boundary Faraday error of 0.00174 pT
against 0.397 pT of magnetic change over the first half-second (0.44%).
At switch-on the global error is 0.00763 pT/s through degree 80,
0.00802 through degree 192, and 0.191 through degree 256 when projecting
the full lower equation. Two observation quadratures reproduce this scale
split. Degree 192 was also the upper cutoff used to select earlier
potential patterns: the good result below it is not evidence of uniform
convergence above it. For degree-80 scientific use, test degree-80 fields
and specified finite circuits; do not require a converged microscopic
peak or use the global RMS to excuse a failed circuit. See
``coupled-n052-physical-boundaries-and-ribbons-L080-20261118.json`` and
``coupled-balanced-native-lower-work-spectrum-through256-20261118.json``.

An observation with a **fixed width in kilometres** tests what the
unresolved tail can actually change. Apply a spherical heat kernel to
the startup Faraday defect, not to the model fields in the evolution.
For a 250 km observation width (tangent-plane FWHM) the global RMS is
0.007257 pT/s; all degrees above 256 together contribute at most
0.000068 pT/s RMS. At 100 km the RMS through 256 is already 0.06770
pT/s, and the upper bound including the remaining tail is 0.13302 pT/s.
The bound follows from the total squared norm of the represented native
residual and the decreasing kernel multiplier. It is not a bound on an
unknown continuum field or on a narrow ribbon. Two independent
integration rules reproduce these results. See
``coupled-n052-fixed-physical-footprint-Faraday-at-startup-20261118.json``.

On that patch the difference between the full work and the result
through degree 192 comes almost entirely from the original coupled
patterns: −82.39 mV from the original 32 together and +10.70 mV from
the added fast-response component. The four pure potentials and
fifteen regular currents contribute less than 0.001 mV in total to
that **difference**, not to the rate itself. Removing the fast component
and re-solving worsens the full deficit from −71.48 to −98.99 mV.
This identifies the contributing trial fields, not their physical
location or a reason to discard them. See
``coupled-lower-out-of-band-Faraday-with-and-without-fast-donor-20261118.json``.

There is also a direct test of the metre-scale hypothesis. Split that
same patch into its existing spline weights **without changing the
trajectory**. Weights touching the footprint contribute −133.90 mV;
those strictly on one side contribute +62.41 mV. The subset whose
entire support is sampled more than 10 km from either footprint
contributes +17.64 mV. These are signed contributions, so they cancel
in part. A line term at the footprint cannot do work on a test that
vanishes near it. A magnetic field generated by a sheet can still
extend to such a test. See
``coupled-balanced-distance-supported-lower-Faraday-20261118.json``.

A separate test frees **every** normal-field harmonic on both spheres
through degree 192. Adding the same fifteen currents changes the RMS
current-only startup ribbon test from 22.46 to 23.32 mV. This
comparison tests the current response using the known driving normal
rates, not the complete unfiltered ribbon. Neither more quadrature near
the singularity nor this family of ordinary currents is supported as
the fix. See
``coupled-orthogonal-two-normal-and-broad-current-startup-20261118.json``.

**Which part of the response was missing?** On the 52-pattern solution
we tested every native potential equation at switch-on and added one
candidate rate per boundary from that work. An approximate inverse of
each sphere's magnetic self energy selects a spatial pattern; the
original coupled energy, including both spheres and all currents, and
the original Hall load determine its amplitude. No measured patch or
ribbon selects a pattern. Re-solving with the lower pattern alone
changes the smallest patch's startup error from −71.48 to +5.16 mV;
the upper alone gives −71.01 mV. With both, it is +5.75 mV, and the RMS
across all three patches falls from 58.48 to 4.59 mV. The improvement
is not uniform in time: on the smallest patch the 0.5--5 s signed
defect changes from −0.046 to −2.36 mWb. On the twelve independent
ribbons the degree-192 **current-only** startup RMS, with both normal
rates supplied by the electric laws, falls from 12.59 to 10.27 mV.
This isolates a missing lower potential response on the tested patches.
It does not establish full-ribbon, current or energy convergence. See
``coupled-n052-n054-native-patches-and-analytic-image-control-20261118.json``
and ``coupled-n052-n054-conditional-current-startup-ribbons-20261118.json``.

The small patch also shows why two output voltages are not an interval
mean. Its corrected defect is positive at both 0+ and 0.5 s, but is
negative between 0.008 and 0.383 s, reaching −23.15 mV at 0.106 s.
Direct time quadrature confirms the −4.59 mWb interval integral. The
same trajectory's largest finite-area current imbalance over all four
states is 0.199 mA on 24 lower patches and 0.0194 microamperes on four
upper patches. These are independent checks of time integration and
current continuity, not substitutes for full-ribbon or energy balance.
See ``coupled-n052-n054-physical-patch-continuous-time-control-20261118.json``
and ``coupled-n054-dynamic-boundary-current-20261118.json``.

The better patch result is **not** uniform spatial convergence. At switch-on,
the global lower Faraday defect averaged at 250 km goes from 0.00726 to
0.01055 pT/s in the 52- and 54-pattern solutions. At 100 km the corresponding
degree-256 observations improve from 0.06770 to 0.01492 pT/s. These are
two fixed observation widths applied to the same equation, not changes in the
simulation filter. See ``coupled-n054-lower-surface-Faraday-over-the-step-20261118.json``.

At the separating footprint, a different condition is measurable without
assigning any thickness to the sheet. The two limiting electric fields
must agree **along** the same footprint. At 5 s their RMS difference
increases from 0.000081 to 0.01091 microvolts per metre: 0.064% of the
54-pattern total tangential field, or 0.16% of its driven change there.
Subtract the two trajectories at the same points. The added pure lower
potential contributes 0.01083 microvolts per metre to that change; all
previous directions readjusted together contribute only 0.00000091.
The lower chart gradients evaluated using separately traced field lines
reproduce the jump at the two probe longitudes to about 0.0000011
microvolts per metre. This localizes a **discrete interface error** to the
slope of one potential direction; it neither implicates the logarithmic
FAC nor identifies the cause of every ribbon error. See
``coupled-n052-n054-footprint-jump-by-physical-source-20261118.json``.

For a **pure** lower potential with no additional FAC or sheet, choose a
direction whose physical slope across each footprint agrees on both sides.
The charts already share its value and along-footprint derivative; matching
the derivative with respect to the common apex radius then matches its
physical gradient. This does not match or constrain the slopes of the
*total* solution: the return and sheet currents must remain free. The
adjusted pure trial retains 99.9996% of its work against the original
unresolved equations. Independent evaluation of its two Ohm fields gives
an electric jump only :math:`1.68\times10^{-11}` of the unmatched trial's.
This is a test of the individual spatial pattern, not of its new coupled
amplitude. See ``coupled-n052-pure-lower-transmitting-native-trial-20261118.json``.

The coupled re-solve confirms that localization. With the same 54
patterns except for the matched lower slope, the tangential electric
jump at 5 s falls from 0.01091 to 0.0000804 microvolts per metre
(the 52-pattern parent gave 0.0000813). The normal-current transmission
residual at the same time is essentially unchanged: 0.55415 microamps
per metre RMS on both 54-pattern histories. These are the actual
limiting fields on both sides, at the same 384 longitudes and both legs.
No finite sheet thickness was chosen. This repairs the additional
electric jump; it does not by itself certify an inductive ribbon or
the global energy budget. In fact, the independently measured startup
lower-boundary Faraday errors at averaging widths of 100, 250 and
500 km are unchanged to the reported precision: 0.01492, 0.01055 and
0.00560 pT/s on both 54-pattern histories. See
``coupled-three-trajectory-physical-footprint-comparison-20261118.json``
and ``coupled-transmitting-n054-lower-surface-Faraday-over-the-step-20261118.json``.

For comparison, on the **unmatched** 52- and 54-pattern trajectories the
actual twelve startup ribbon defects change from 18.49 to 17.83 mV RMS,
but the largest increases from 30.19 to 43.47 mV. The latter circuit stays
119.65 km from the sheet. The largest integrated defect in 0.5--5 s is
34.89 and 35.10 mWb respectively. This comparison includes actual electric
arcs and both actual magnetic normal fields, native toroidal flux and
native own-sphere and sheet corrections; the remaining poloidal field is
observed through degree 80. These are finite-loop tests, not a request
for metre-scale accuracy of the field. See
``coupled-n052-n054-actual-native-faraday-L080-20261118.json``.

Repeating that complete measurement on the **slope-matched** 54-pattern
trajectory changes the startup voltage on the 119.65 km circuit by
only 1.5 nanovolts; it still misses Faraday by −43.47 millivolts.
The lower and upper electric arcs are 812 and 1,256 km long. These
lengths and the circuit's distance from the sheet are distinct; neither
sets the bandwidth of a line integral with sharp edges.
The largest change on any of the twelve circuits is below 4.6 nanovolts
at switch-on and 3.4 microvolts at the later saved times. Thus the
footprint slope caused the extra **local** electric jump, not this
finite-loop discrepancy. This comparison does not remove the magnetic
field of the physical separating sheet. See
``coupled-matched-footprint-independent-native-ribbon-comparison-20261118.json``
and ``coupled-physical-ribbon-sizes-and-separator-distances-20261118.json``.

The change on the 119.65 km circuit has a different source from the
footprint jump. Its electric circulation agrees exactly at switch-on:
the two histories start from the same state under the same new drive.
The lower and upper added magnetic rates contribute −13.44 and +12.98 mV
to the difference, almost cancelling. The readjustment of the 52 earlier
patterns contributes −15.27 mV, taking the signed defect on that circuit
from −27.74 to −43.47 mV. This identifies which fields changed the
finite-band result, not the cause of the entire original residual. Six
smooth closed-FAC tests not in the evolution space improve from 4.70 to
3.58 mV RMS at switch-on (degree-96 magnetic observer). Their comparison
keeps the actual return currents on the lower sphere; no logarithmic
profile or sheet amplitude is used as a test. See
``coupled-n052-n054-actual-ribbon-by-potential-at-load-switch-20261118.json``
and ``coupled-n054-heldout-smooth-closed-Faraday-20261118.json``.

On that circuit the actual electric term is +0.6770 V and the magnetic
flux rate is −0.7205 V (degree 80 on the remaining poloidal field). Their
departure from Faraday balance is 6.4% of this circuit's electric term,
despite a twelve-ribbon RMS fraction of only 0.047%. An independent
volume observation, with 80 radial terms, gives −43.61 mV at degree 80
and −43.42 mV at degree 96. The two new potentials' direct fluxes still
sum to just −0.462 mV when their own continuation is evaluated through
degree 256. Neither comparison bounds the remaining volume field above
its tested degree. See ``coupled-n052-n054-physical-loop-size-and-signal-20261118.json``,
``coupled-n052-n054-actual-native-ribbons-from-volume-through096-20261118.json``
and ``coupled-n054-actual-ribbon-two-potential-continuation-through256-20261118.json``.

Separating that *change* by magnetic source at degree 96 gives −11.55 mV
from the readjusted upper magnetic potential trace (including its FAC
particular trace) and −6.51 mV from the separating sheet's poloidal
field with its upper image. Other terms partly offset them. Both numbers
agree within 0.001 mV at degree 80. These are physical contributions to
the difference between two solutions, **not** independent estimates of
the error in either source. They give a sharper target for the coupled
check than another pointwise comparison at the footprint. See
``coupled-n052-n054-ribbon-change-by-magnetic-source-20261118.json``.

For four closed ribbons there is a second way to ask the same physical
question. Represent each as two transported unit test currents plus
the oriented return arcs on the lower sphere; the divergence-free part
of the return is obtained from the surface Poisson equation. Neither
observed field selects this test. At startup the four native circuit
defects range from −49.27 to +30.27 mV. The magnetic observer also
includes the independently integrated separating sheet and its upper
image beyond the magnetic work's degree 256. Once that known difference
in what is evaluated is accounted for, the two forms agree to **0.050 mV**
on all four startup circuits, and to **0.054 mWb** on all three time
intervals. Agreement about a nonzero defect is not agreement with
Faraday's law. This comparison applies to the parent and these closed
paths, not to all cap paths or to the 37-pattern solution.
See ``coupled-broad-regular-closed-current-work-on-unchanged-lower-load-20261118.json``
and ``coupled-closed-ribbon-variational-and-sheet-tail-error-separation-20261118.json``.

The eight **upper-connected** ribbons have one return arc on each sphere.
To represent a wire carrying one ampere, specify the work it does on a test
voltage: its two endpoints evaluate the voltage difference. Use the actual
conserved tube-flux measure. A bounded test voltage need not vanish where
a field line grazes the upper sphere. Normalizing a kernel in the grazing
*current numerator* gave the correct total current but did not reproduce
even smooth endpoint voltages reliably. With the flux measure, eight
independently sampled Cartesian test voltages on both spheres agree to
:math:`2.1\times10^{-13}` in normalized units (test order 56). Neither
construction changes the simulated current.

On the **same 33-pattern trajectory**, the corrected circuit work and
direct integration of the actual electric arcs agree to 0.30 microvolts
at switch-on. Including the magnetic term and comparing the same
separating-sheet bandwidth, the two measurements of the Faraday defect
agree to 0.38 mV on all eight circuits at switch-on, and to 0.18 mWb on
each saved interval. The largest *physical* startup defect on these
circuits is 60.21 mV. On this trajectory the error is therefore visible
in both the independent field measurements and the weak magnetic
equations tested outside the evolved space. It is not just a near-sheet
point value, an orientation mistake in these arcs, or disagreement about
the measured voltage. This does not prove the continuum equations or
establish which further spatial directions would suffice. See
``coupled-cap-ribbon-flux-measure-dual-tests-20261118.json`` and
``coupled-n033-cap-ribbon-native-equation-versus-independent-flux-20261118.json``.

Does the missing current require a singular shape? On the same 33-pattern
solution, 29 **smooth**, globally current-balanced bundles on the two
upper-connected caps have a 17.27 mV RMS startup work defect. They vanish
at the footprint and poles and include their required returns on both
spheres. Adding them to the slope-matched 54-pattern magnetic trial
lets all previous fields readjust. On eight independent cap circuits,
*if both normal rates are supplied from the electric laws*, the RMS
startup defect is 10.13 mV before enrichment, 8.94 mV with axisymmetric
currents, 5.41 mV through longitude order one and 5.51 mV through order
two (degree-192 observation). Changing the new magnetic-energy degree
from 48 to 96 changes the last value by less than 0.001 mV. The three
independent lower crossing patches do not similarly improve. Thus
ordinary currents matter at resolved scales, but satisfying their own
new equations is not a test of the actual normal fields or a cure for
the full Faraday discrepancy. See
``coupled-broad-upper-connected-current-trial-and-parent-equations-20261118.json``
and ``coupled-upper-connected-current-three-mass-two-observer-startup-ribbons-20261118.json``.

The actual switch-on flux can also be checked without replacing
either boundary normal by an electric condition. Measure both scalar
traces, distributed FACs, the sheet and their magnetic images on the
same twelve circuits. The widest longitude space does **not** give
the smallest error:

=====================  ====================  ======================
Added cap currents     Twelve-loop RMS (mV)  Worst loop, signed (mV)
=====================  ====================  ======================
None                                  17.30                  −43.42
Axisymmetric                          16.60                  −41.22
Through order one                     13.06                  −28.14
Through order two                     14.28                  −32.75
=====================  ====================  ======================

The worst loop is the same circuit in every row. This table uses
degree 96 for the remaining distributed poloidal field and scalar
continuation, retaining the native own-sphere, sheet and toroidal
terms. At fixed observation bandwidth, changing the new currents'
magnetic-energy degree from 48 to 96 changes the worst-loop result
by less than 0.004 mV in every row. From order one to two, the new
directions contribute −12.38 mV there, while all previous fields
readjust by +7.77 mV. This resolves a non-monotone change in an
independent observable, not the cause of its entire error; it is not
a reason to tune the longitude order to this loop. The same-rule
geometry-only flux measurement replays direct volume reconstruction
on two previous histories to within 0.000001 mV and 0.000001 mWb.
See ``coupled-broad-cap-independent-complete-startup-ribbons-L096-20261118.json``
and ``coupled-broad-cap-heldout-loop-change-by-magnetic-source-20261118.json``.

Does the gain persist during evolution? On the 54-, 71- and 83-pattern
histories the largest **integrated** defect on these same twelve loops
over 0.5--5 s is **32.35, 32.63 and 32.56 mWb**, respectively.
This compares the actual endpoint flux change with the independently
integrated electric circulation, not two estimates of a time derivative.
The magnetic observer uses the same degree 96 in all three cases; the
new-current energy uses degree 48 on the 71-pattern run and 96 on the
83-pattern run. The lower startup error is not evidence of convergence
of the later interval. See
``coupled-cap-current-actual-dynamic-ribbons-n054-20261118.json``
and its ``n071`` and ``n083`` companions.

The absolute maximum does not tell the whole story. On the 83-pattern
history the 32.56 mWb interval discrepancy is 0.020% of the 161.65 Wb
electric integral on that circuit. In contrast, at switch-on a *closed*
circuit 111 km from the separating sheet has no change in electric
circulation at all: both arcs see the unchanged lower load. Its
magnetic flux rate nevertheless changes by **25.07 mV** (22.90 mV
on the 54-pattern parent). This is an absolute spurious induction
signal, not a percentage of a nearly zero voltage. See
``coupled-unchanged-ionospheric-circuits-and-driven-cap-controls-20261118.json``.

There is a different, **switch-on only** control. Allow the magnetic
potentials on *both* spheres to vary independently in every spherical
harmonic through a common degree. When a complete harmonic band is
present, it replaces the old spline interpolation of a pattern from
that same band; keeping both amounts to testing their tiny difference.
This removes a near duplication without damping currents or clipping
magnetic-energy eigenvalues. On the 83-pattern trial the twelve-loop
RMS falls from 14.28 mV to 9.56 mV through degree 13, and to 7.25 mV
through degree 96; intermediate degrees are not monotonic. These numbers
use independently reconstructed magnetic normal fields and the curl of
the actual boundary electric fields. Using the original magnetic work
for the cross terms instead gives 9.53 and 7.20 mV. This identifies
missing response to ordinary smooth boundary fields, not a converged
time history. See
``coupled-cap-current-and-nonduplicated-normal-bands-physical-cross-20261118.json``,
its ``native-cross`` companion and
``coupled-potential-donor-interpolation-energy-and-ribbon-remainder-20261118.json``.

For a time-dependent control, retain the two boundary potentials as
**independent evolving unknowns**. Do not prescribe their normal
magnetic rates after switch-on. Re-solve with 54, 71 and 83 current
and potential patterns and with both added harmonic spaces through
degree 0 (none), 2, 4 and 8. The magnetic couplings use reconstructed
normal fields; both Hall work directions and the drive are integrated
from the surface loads. On the 83-pattern trial, going from degree 0
to 8 reduces the worst startup defect from 32.75 to 25.63 mV, but the
quiet closed circuit changes from 25.07 to **25.63 mV** and the largest
0.5--5 s defect from 32.56 to **33.12 mWb**. Repeating the load integrals
with 9 rather than 5 meridional points per panel and 288 rather than 256
longitudes changes none of these figures at the precision shown.
Replaying the **old** forcing in the 243-coordinate trial leaves a
residual of only −0.088 microvolts on that closed circuit. The
post-step discrepancy is not initial drift or uncertainty in this
load quadrature. This does not rule out other errors in the magnetic
representation or work. On that same 243-coordinate history, independently
integrating the surface current, volume FAC and separating-sheet current
gives a largest state imbalance of 0.00020 A on 24 lower patches and
:math:`1.95\times10^{-8}` A on four upper patches; the largest surface
outflows are 1,151 A and 44.8 A, respectively. Passing those finite-area
current tests does not imply that the magnetic flux rate is correct.
See ``coupled-freely-evolving-two-boundary-harmonics-L008-q9-20261118.json``
and its ``q5`` control,
``coupled-free-two-boundary-unchanged-load-and-quiet-ribbon-step-20261118.json``
and ``coupled-free-two-boundary-n083-L008-independent-physical-patch-current-20261118.json``.

**Does the closed-circuit check require metre-scale fields?**

No. Average complete, oriented field-line loops over a fixed patch of
closed tubes. Use the same weights for the two ionospheric electric arcs
and the magnetic flux. This changes the observation, not the forcing,
conductances, current sheet or spatial trial. A sharp wire can remain
sensitive to short spatial scales even when it is far from the sheet.
For finite widths, specify the footprint FWHM (across and along the
arc on one leg); do not assume its conjugate footprint has the same size.

On the 243-coordinate history the nominal 100 km bundle measures
100 by 100 km on the reference leg and 90 by 79 km on the other leg.
Searching the **whole** closed bundle, not just its central contour,
gives a closest approach of 30.5 km to the separating surface (111.1 km
for the central contour). The 250 km bundle farther inside remains
221.7 km away. Doubling the global seed grid of the continuous closest
point search reproduces these distances; this is not a certified global
distance bound. No quadrature node is offset to obtain these results.

Only the upper drive changes at switch-on. Each closed loop has two
unchanged lower loads, a continuous magnetic state, and no electric
work along its field-line legs. Thus the *change* of its electric
circulation is exactly zero, as is the required change of its total
flux rate; the pre-step residual is measured separately. This is not a
requirement that the local magnetic field everywhere on the loop stay
fixed. At later times compare actual endpoint flux differences with the
time integral of the independently evaluated electric arcs.

The raw, entirely band-limited flux estimates are **not** validation
results. For example, raising only the observation cutoff from 80 to 96
changes the inferred startup flux-rate change from −2.49 to −23.64 mV
on the 100 km bundle and from +43.46 to +16.69 mV on the 250 km bundle.
These numbers are not comparable to the earlier sharp-loop measurement
with separately reconstructed native magnetic terms. Changing the rule
for the electric arcs reproduces the central sharp-loop four voltages
to within 0.01 nanovolt. The remaining question is whether independently
converged *magnetic* observations on these fixed widths satisfy Faraday,
and whether they converge under balanced refinement of the evolution.
Neither a resolved current balance nor an unresolved point value can
answer it. Geometry, actual electric integrals, and paired magnetic
cutoffs are recorded separately in
``coupled-closed-bundle-full-support-distance-to-separator-20261118.json``,
``coupled-closed-bundle-physical-electric-q56-20261118.json``, and
``coupled-closed-bundle-physical-flux-L096-r20-q32-20261118.json``.

Separating the magnetic components changes the diagnosis. Reconstruct the
toroidal field independently from the radial currents on each sphere;
keep *all* poloidal fields at the same harmonic cutoff, including both
scalar potentials and the volume and sheet currents' upper-boundary image.
On the 250 km bundle, increasing the poloidal cutoff from 128 to 160 to
192 gives +25.33, +25.32 and +25.31 mV at switch-on. At 192 the
all-harmonic observer gives +25.23 mV. Also replacing the lower
boundary's own magnetic contribution by its independent joined-sphere
calculation gives +25.41 mV (order 12 for the electric-arc geometry
of the magnetic test). These three values are a cross-check, not a
rigorous uncertainty bound. On the 100 km bundle the
first method gives +16.84, +17.34 and +17.53 mV; the all-harmonic
observer still varies substantially. The measured electric *change* is
zero on both. The wider bundle is evidence of a resolved-scale residual,
not simply an ill-defined field on the sheet. These values use the first
native toroidal rule, and are not bounds on omitted poloidal energy or
on error in the evolved spatial trial. See
``coupled-closed-bundle-poloidal-band-native-toroidal-L192-k48-m40-r6-20261118.json``
and ``coupled-closed-bundle-independent-Faraday-L192-r20-q32-k48-m40-r6-20261118.json``.

One source of earlier apparent nonconvergence can be isolated without a
new trajectory. At a *fixed* angular degree of 48, resample the same
measured volume/sheet current on 48, 80 or 96 radial interpolation
nodes before applying its poloidal Green map, including the upper
image. On the 100 and 250 km bundles the 48-to-96 changes are 36.44
and 33.99 mV in magnitude; the 80-to-96 changes are only 0.36 and
0.34 mV. Raising the Green quadrature from 128 to 192 at fixed source
changes both by less than 0.000001 mV. Thus the radial representation
of the *source* explains most of the old coarse-to-fine shift, not
the line tracing or the radial integration of that fixed source.
This is not an estimate of the entire remaining Faraday error. On the
250 km bundle the high-band measurements are +23.17, +25.28 and
+25.33 mV for the nested 54-, 71- and 83-pattern trials and +25.31 mV
when both free degree-eight boundary spaces are evolved. None of
these refinements removes the resolved-width startup signal. See
``coupled-closed-bundle-poloidal-current-source-common-band-radial-audit-20261118.json``.

The global energy comparison behaves differently. Integrate the actual
lower and upper boundary work independently for this same trajectory,
including their signs and the external drive. The finite-band magnetic
energy includes the lower ball and all current/potential cross terms.
At switch-on its rate falls short of net input power by 639, 315 and
155 kW at degrees 48, 96 and 192, against 95.53 MW of net input. Over
0.5–5 s the corresponding energy shortfalls are 1.77, 0.879 and
0.436 MJ. This is convergence of an observed energy balance; it is not
a proof of zero omitted energy, nor does it cancel a local ribbon
voltage. See ``coupled-free-boundaries-controlled-band-energy-and-work-20261118.json``.

The electric comparison also holds on the unmatched 52- and 54-pattern
solutions. On the circuit 119.65 km from the sheet the two startup
voltages agree to 0.05 microvolts on each history. This is expected
at switch-on (same state and drive), but the comparison can also be
made during evolution: the largest difference on that circuit over
the other three saved times is 13 microvolts. In contrast its
54-pattern startup Faraday imbalance is 43.4 **millivolts**. This
distinguishes an error in the *observation of electric work* from an
error in the magnetic response to that work; it does not establish
that the boundary constitutive law is physically exact. See
``coupled-n054-cap-ribbon-native-electric-and-return-magnetic-20261118.json``.

There is also a purely magnetic check that needs no representation of a
singular **test** current. On each interior sphere, an ideal unit wire on
a known field line has current measure :math:`\pm d\mathbf{x}/dr`: its
radial transport is one ampere, but its direction is that of the *curved*
line. Project its moments directly, include the return arcs on both
spheres, and pair its magnetic field with the actual simulated field.
Only their mutual energy is used, never the wire's self energy. On two
upper-connected circuits of the unmatched 54-pattern history this agrees
with the independent integral of the magnetic vector potential around
each perimeter within :math:`2\times10^{-12}` V at the four saved times
and :math:`2\times10^{-11}` Wb on the three intervals, at both degrees
48 and 96 when the *same* bandwidth is used on both sides. This checks
the magnetic signs, boundary traces and cross terms **of those observed
fields**, not their angular tails or the dynamical energy balance. Use
``coupled-n054-cap-circuit-reciprocity-with-physical-traces-L96-20261118.json``
and its degree-48 companion. The earlier diagnostic records named
``curved-cap-circuit-magnetic-energy-versus-flux`` dropped the trace
channel axis in the perimeter calculation and are superseded; neither
the simulated fields nor the original Faraday observer did so.

This distinction matters even 119.65 km from the sheet. At startup,
using degree 96 for every magnetic component gives **+41.77 mV** on
that loop. Evaluating the toroidal field from its actual transported
currents changes this by −72.42 mV; using the native boundary-potential
and separating-sheet contributions changes it by another −12.77 mV,
giving **−43.42 mV**. Refining the native toroidal radial integration
from order 8 to 16 changes it by only 0.042 mV on this circuit; this
is a control, not a bound on every remaining source of error. A finite
loop is the right observable, but a harmonic cutoff used to *measure*
it can still give the wrong sign. Removing that observation error does
not remove the remaining physical defect. See
``coupled-n054-magnetic-ribbon-observer-budget-at-fixed-scale-20261118.json``.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/coupled-regular-current-and-ribbon-equations-at-switch-on-20261118.png
   :alt: Broad closed current bundles have nonzero startup work. On four independent ribbons the variational and magnetic/electric field checks agree closely after accounting for the measured sheet contribution above the working bandwidth.

   Both panels use the same 33-pattern trajectory at switch-on. The
   sheet contribution reconciles two observations; adding it to a
   plotted value does not correct the simulated trajectory.

The time and spatial approximations can be tested on fixed physical loops.
The table gives the largest absolute Faraday defect at 0.5 s, in mV.
Columns vary the number of temporal directions and the degree of the
poloidal magnetic reconstruction (192 or 256); the physical loops,
electric loads and spatial trial are unchanged. The boundary patches
use the native own-potential flux and direct poloidal sheet flux
(including its upper-boundary image). The field-line ribbons use both
native own-potential contributions and the toroidal flux from the
actual volume and sheet currents. Their poloidal sheet flux is
integrated directly through each traced, finite-width ribbon, including
its upper magnetic image. The remaining poloidal terms are finite-band.
These magnetic terms replace their matching finite-band contributions;
none is inferred from the electric circulation.

======================  ========  ========  ========  ========
Physical loops          24 / 192  24 / 256  32 / 192  32 / 256
======================  ========  ========  ========  ========
24 lower patches           43.03     43.43     47.86     47.24
4 upper patches            10.75     10.76      6.70      6.69
12 field-line ribbons      34.44     34.24     11.36     12.07
======================  ========  ========  ========  ========

A time-integrated test compares magnetic flux from the two saved states
against electric circulation from the exact interval mean of the computed
trajectory. At degree 192 the worst ribbon defect over 0--0.5, 0.5--5
and 5--20 s falls from 0.0613/0.1074/0.0281 Wb at 24 directions to
0.00880/0.02269/0.01399 Wb at 32. At degree 256 the corresponding
32-direction ribbon errors are 0.00888/0.02423/0.01374 Wb.
At 32 directions and degree 192 the worst
lower-patch errors are 0.0273/0.0731/0.0458 Wb. The last interval
*worsens* from 0.0412 Wb at 24 directions, despite the improvement
in its instantaneous endpoint errors. Do not infer an interval
balance from a few instantaneous samples.

At 32 directions and degree 192, the 0.5 s RMS Faraday defects are
0.308%, 0.00142% and 0.0115% of the induced electric path scale on
the lower patches, upper patches and ribbons, respectively. These are
ratios of RMS values, not bounds on individual fields. On the same
patches and four times, the largest mismatch between surface-current
outflow and the independently integrated volume-plus-sheet current is
0.90 mA below and 0.086 microamps above.

The remaining lower-patch error is **not primarily an electric jump at
the footprint**. On the worst lower patch of the original 32-direction
history at 0.5 s (magnetic degree 192), the integral of the absolute
tangential jump over the actual crossing arc is 0.297 mV. The Faraday
defect on that very patch is +47.86 mV. The interface term in the
observed circulation accounts for at most 0.63% of the defect.
This does not rule out errors in the fields on either side. Separately,
the interior magnetic circulation agrees with the transported volume
and sheet current to 0.146 mA on 60 finite loops at the finest tested
rule. These are different physical tests; neither validates the
time evolution. See :ref:`igrf-physical-interface-tests`.

On the same lower crossing with 32 patterns plus the startup pattern,
the unchanged lower load has an initial circulation of only
:math:`1.1\times10^{-7}` mV. In a steady start its normal magnetic
flux rate should therefore be essentially zero, even though FAC and
tangential magnetic rates may change when the upper drive steps.
The independently reconstructed initial flux rate is instead
**−194.6 mV** at observing degree 256 (−189.1 mV at 80).
At 0.5 s the magnetic and electric sides are −827.18 and +868.04 mV:
the +40.87 mV defect is not an unresolved voltage at the footprint.
The absolute interface contribution on this very arc is 0.296 mV
(less than 0.73%). Even the integrated 0--0.5 s test still misses
by −24.42 mWb against +252.88 mWb of electric circulation integrated
in time. With 28 plus the startup pattern it misses by −23.27 mWb.
Thus the early improvement on the field-line ribbons does not also
establish convergence on the ionospheric patch. These are different
surfaces. See ``coupled-enriched-matched-lower-faraday-and-interface-n028-n032-20261118.json``.

Is the sharp edge of that patch asking for a function outside the
model's spatial approximation? A separate test weights the same
crossing with three smooth functions **exactly in the lower scalar
space**. Their effective areas are 117,950, 77,971 and 73,721 km².
Across six histories the signed electric integrals agree with the
assembled electric rows within :math:`2.8\times10^{-11}` V. At 32
plus the startup pattern, the **assembled** Faraday work defects on
these tests at switch-on are nevertheless −139.38, −189.35 and
−191.36 mV. Over the first 0.5 s the defects are −20.87, −28.34 and
−26.96 mWb, using the actual end states and exact mean electric work.
Thus the reduced magnetic evolution does not satisfy even these
representable scalar rows. This diagnoses time-space restriction; it
does not exclude a further error in reconstructing the magnetic field.
The same test functions must be paired with the native lower-potential
flux rather than treating a finite harmonic reconstruction as complete.
See ``coupled-enriched-complete-smooth-crossing-rows-from-independent-normal-transfer-20261118.json``
and ``coupled-matched-smooth-crossing-physical-and-assembled-by-side-20261118.json``.

This distinction can be tested without either using the ODE for the
observed magnetic flux or discarding high-degree lower-potential
flux. Replace just the analytic one-sphere self contribution by a
native scalar-potential integral; keep the reflected field at the upper
boundary and all other current/potential couplings. At the **same**
magnetic rule the physical and assembled defects on the smallest
smooth patch are both −203.050 mV at startup (original 32 patterns,
degree 192) and −419.663 mV (finer 24 patterns, degree 256). Over all
three smooth weights and four times, the two calculations differ by
at most 1.3 nV and 17 nV respectively. Observing the first trajectory
at degree 256 instead changes the startup result by 12.11 mV, not
203 mV. Thus for these matched spatial representations the large
residual is a failure of the reduced evolution to satisfy a retained
spatial equation, not a different definition of Faraday, the use
of a discontinuous test, or a spurious electric voltage. Matching
the discrete problem does not prove continuum accuracy. See
``coupled-complete-native-smooth-crossing-physical-and-ode-baseline-20261118.json``.

Dividing the original 32-pattern result by the smallest test's effective
area gives a mean radial-field-rate error of −2.75 pT/s. The unchanged
lower electric field calls for essentially zero at switch-on, so a
percentage at that instant would be misleading. The area is
:math:`\int_S \chi\,dS`, not the area of a strip a few metres wide.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/coupled-localized-faraday-figure-layout-20261118.png
   :alt: A weighted ionospheric patch spans the separating footprint. Independent and assembled defects agree far from zero.

   Left: the smallest smooth test on the traced ionospheric surface.
   Right: each point pairs the same state, time and test. The diagonal
   means the two ways of measuring a defect agree; only the origin
   satisfies Faraday in both. Crosses change the magnetic observation
   degree without changing the evolved state.

Letting the FAC and the two boundary potentials of the existing startup
pattern evolve independently did **not** fix this error. From 33 to 35
response patterns, the smallest smooth patch changes from −191.36 to
−191.20 mV at switch-on and from −26.96 to −26.92 mWb over 0--0.5 s.
An independent measurement on the sharp crossing likewise changes from
−194.59 to −194.42 mV. Adding rates from later times instead also fails:
using four such patterns gives −192.45 mV and −27.83 mWb. Neither extra
freedom in that one spatial pattern nor more time samples supplies the
missing response. See ``coupled-independent-block-and-parent-native-lower-equations-20261118.json``
and ``coupled-n032-multitime-response-patterns-held-out-native-equations-20261118.json``.

There is also a patch-independent test. Project the **complete native
startup equations** on each sphere onto ordinary spherical harmonics,
using the physical solid-angle measure. Even retaining only degrees
1--24, the missing normal magnetic rate is 0.0465 pT/s RMS below and
0.0109 pT/s above. The lower value rises to 0.1165 pT/s through degree
80. These are rates over the sphere, not pointwise values at the
separator. Use their two-sphere current-free magnetic continuation to
supply three new trial patterns (degrees 1--24, 25--48 and 49--80).
Only the **added patterns** are current-free: the coupled solve still
evolves the original FACs, sheets and both boundary potentials. No
local voltage selects a pattern or sets its rate. See
``coupled-normal-flux-equation-lower-n032plus-20261118.json`` and
``coupled-normal-flux-equation-upper-n032plus-20261118.json``.

Re-solving gives −170.09, −149.56 and −151.53 mV at startup on the
smallest smooth patch as the three bands enter in turn, versus −191.36
mV in the parent. A separate elimination of the parent rate variables
at the instant of the load change reproduces these rates within
:math:`10^{-6}` mV. In the 36-pattern trajectory the signed defects on
that patch across the three time intervals are −17.86, +4.88 and +9.44
mWb, versus −26.96, +8.29 and +13.62 mWb. The **independent physical**
sharp-patch calculation changes from −194.59 to −155.16 mV at startup,
but from +40.87 to +40.85 mV at 0.5 s. This is an improvement, not
monotone convergence or a cure for the early transient. See
``coupled-normal-flux-response-step-n036-20261118.json``,
``coupled-whole-boundary-ritz-independent-startup-20261118.json`` and
``coupled-normal-response-physical-lower-crossing-n036-20261118.json``.

The **whole lower sphere**, rather than a single patch, tells a
different part of the story. Through degree 80 the native equation
residual at startup falls from 0.11646 to 0.05418 pT/s RMS. Its
endpoint flux-density error over 0--0.5 s falls from 0.01793 to
0.00763 pT (through degree 24, from 0.00715 to 0.00100 pT).
The latter is measured using the actual magnetic endpoints and the
time integral of the load. The instantaneous degree-80 residual at
20 s instead rises from 0.000149 to 0.000180 pT/s, so not every
quantity improves. Independent finite-area current continuity on the
same 36-pattern history holds within 0.203 mA on 24 lower patches
and 0.020 microamps on four upper patches across the four states.
See ``coupled-normal-response-actual-history-lower-bands-20261118.json``
and ``coupled-normal-response-and-parent-boundary-current-20261118.json``.

An independent reconstruction of both normal magnetic fields and both
electric loads confirms the scale dependence. The first lower-sphere
interval error falls from **4.52% to 1.92%** of the actual RMS magnetic
change through degree 80 and from 2.25% to 0.31% through degree 24.
The later degree-80 interval errors are 0.0281% and 0.00965% on the
36-pattern trajectory. Upper-sphere startup also improves, from 0.01214
to 0.00731 pT/s through degree 80, but the 0.5--5 s upper interval
worsens from 0.000934 to 0.001120 pT. The largest startup voltage
defect on the twelve field-line ribbons falls from 60.03 to 34.47 mV.
In the first interval, however, only three ribbons improve and the
largest defect grows from **8.70 to 10.47 mWb**. These ribbon measurements
retain the native potential and sheet contributions; the distributed
poloidal field is observed at degree 80. The same-history volume-energy
and balanced spatial-band controls remain distinct requirements. See
``coupled-normal-response-independent-whole-sphere-and-native-comparison-20261118.json``
and ``coupled-normal-response-and-parent-actual-native-faraday-L080-20261118.json``.

Which part of a ribbon changed? On the closed longitude ribbon at 0.7 rad
the first-interval defect crosses zero, from −2.34 to +6.75 mWb. Of the
+9.09 mWb change, +6.67 mWb comes from the harmonic field reconstructed
from the two actual boundary normals (degrees 1--80); only +0.0011 mWb
comes from the above-band sheet and its image. On another fixed ribbon
the error falls from −8.70 to +0.18 mWb. Neither comparison attributes the
*entire* error to one sector. In a separate startup test, replacing both
normal rates by the independently known load-step target still leaves
35.6 mV on the worst 36-pattern ribbon with the zero-normal poloidal
current field observed through degree 192 (48.6 mV through degree 80).
That difference is an observation uncertainty, not a measured sheet width.
See ``coupled-normal-response-fixed-path-component-attribution-20261118.json``.

Changing **only the magnetic observation** separates radial from angular
error. On the fixed 33-pattern parent, 128 to 192 radial Chebyshev terms
at angular degree 192 change the zero-normal poloidal current voltage
at startup by at most 6.3 nV over the twelve ribbons. Degrees 193--256
at fixed radial order 128 add up to 1.31 mV. The two independently
sampled volume fields agree within 5.9 nV at matched cutoffs.
The conditional worst startup defect changes from 34.73 to 33.93 mV
under the combined refinement. This controls the *measured* radial
error in this sector and experiment, not all errors or the angular tail
above degree 256. See
``coupled-same-current-ribbon-spectral-controls-and-physical-voltages-20261118.json``.

Changing the **solved current response** is a different test. Free the
two surface-normal rates independently through a specified harmonic
degree, remove their overlap with the original magnetic energy, and
re-solve the remaining startup equations. With normals free through
degree 192, adding three more coupled rate patterns from later times
changes the worst independent current defect from 54.85 to 54.71 mV
(current observation degree 192). No ribbon voltage selected these
patterns. Neither guaranteed normal balance nor these extra patterns
establish current compatibility. This is an instantaneous diagnostic,
not a new trajectory or an adopted closure. See
``coupled-joint-current-and-normal-startup-control-20261118.json``.

Two independent results narrow the interpretation. On all 60 fixed interior
loops, refining the native shell reconstruction reduces the largest current
defect from 0.414 to 0.0673 mA and its rate defect from 1.46 to 0.101 mA/s.
The independently evaluated tangential electric jump on the lower footprint
is at most :math:`4.1\times10^{-10}` V/m on 384 longitudes, both legs and
four states. These test Ampère circulation and the interface law, not the
magnetic flux of the field through a ribbon. See
``coupled-normal-response-and-parent-interior-ampere-refinement-20261118.json``
and ``coupled-normal-response-n036-footprint-transmission-20261118.json``.

The crossing patch and the field-line ribbons do **not** sample the same
places. Minimizing Cartesian distance in the traced geometry, over each
entire ribbon and both legs of the separating sheet, gives closest
approaches of 30.7--119.7 km. Doubling the all-longitude search grid
reproduces the minima; this is a numerical geometry check, not a
measurement of sheet thickness. The closed longitude ribbon discussed
above stays about 111 km away. Fields there can still depend on the
sheet current through the nonlocal magnetic field. See
``coupled-physical-ribbon-distance-to-separating-sheet-20261118.json``.

Adding one more global response pattern, from degrees 81--192 of the
same two boundary equations, reduces the independently reconstructed
degree-256 sharp-patch defect from −155.16 to −76.92 mV at startup
and from +40.85 to +25.28 mV at 0.5 s. It worsens at 5 s (+1.56 to
+2.14 mV). Increasing the resolved band of this trial direction is not
the same as adding a new sheet profile, or proving convergence from two
successive results. See ``coupled-highband-physical-lower-crossing-n037-20261118.json``.

With the two startup normal rates taken from the independent driver,
the largest signed-voltage magnitude left in the current test changes
from 35.61 to 23.00 mV at the same degree-192 observation. At fixed
37-pattern trajectory the lower-degree observation gives 38.93 mV
instead. Neither number is a converged total ribbon error. See
``coupled-highband-analytic-startup-current-control-20261118.json``.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/coupled-fixed-ribbon-distances-and-startup-current-20261118.png
   :alt: The twelve ribbon surfaces stay 31 to 120 km from the sheet. The signed current test changes on several ribbons when the magnetic observation is refined at fixed solution.

   The same twelve field-line ribbons and the same 37-pattern solution
   in both panels. The right panel changes the observation rule, not
   the evolution or the prescribed load.

The area of a patch is not its bandwidth. On the 33-pattern parent's 73,721 km² test,
degrees 1--24, 25--48 and 49--80 contribute **+5.15, +11.07 and
−20.67 mV** to the startup equation. Their signed sum is only
−4.45 mV of the full −191.36 mV. The degree-24 whole-sphere error
nevertheless agrees with an independent field reconstruction to
less than :math:`10^{-6}` pT/s on each sphere. One must specify whether
an observable is band-limited or uses the full regional shape.
On the same lower patch, degrees 81--128, 129--192 and 193--256
contribute −54.25, −62.22 and −38.71 mV respectively. Together these
explain −155.18 mV of the full signed defect; −31.74 mV remains beyond
the degree-256 projection. Independent 8/576 and 12/768 (meridional
order/longitudes) observations agree
within :math:`10^{-8}` mV in every band. This does not locate a singular
source from its spectrum. See ``coupled-global-native-lower-residual-spectrum-through256-20261118.json``.

Location can be checked without differentiating any field at the
sheet. Split the same smooth patch into its actual local splines.
Those whose support includes the separating footprint contribute
−172.26 mV; those supported strictly on one side contribute −19.10 mV.
The latter have zero trace at the footprint, so a line voltage there
cannot account for their work. The signed work on the subset whose
entire support is sampled more than 10 km away is **+6.21 mV**;
oppositely signed contributions cancel between regions. Doubling the
distance sampling leaves that set unchanged. These are integrals on
test functions, not a physical sheet-width measurement or a spatial
map of error density. See ``coupled-resolved-scales-in-startup-crossing-20261118.json``
and ``coupled-startup-support-actual-knot-geometry-20261118.json``.
At the central chart longitude the first *actual* meridional knots
are 0.335 km (closed side) and 0.712 km (cap side) from the footprint;
the eighth are 21.4 and 45.4 km away. These are same-longitude great-circle
distances, not a prediction of physical thickness. For comparison,
degrees 80 and 256 have nominal wavelengths of 507 and 159 km on this
sphere. A quadrature node much closer than a knot is still an integration
point, not an independent field value. See ``coupled-actual-native-knot-lengths-at-crossing-20261118.json``.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/coupled-spatial-scale-and-support-startup-20261118.png
   :alt: The cumulative patch defect grows above degree 80. Most signed work is on splines touching the footprint; the one-sided tests do not vanish collectively.

   The 33-pattern parent's lower startup equation in two decompositions. Left: retain
   successive spherical-harmonic bands of the equation on a fixed test.
   Right: sum disjoint groups of that test's native splines. Each spline
   is classified by its *entire* support, not by the location of a sample
   or of a presumed microscopic source.

The ribbon voltages are not pointwise footprint tests. On the traced
IGRF geometry their boundary arcs are 171--1,256 km long. On the
closed ribbon at longitude label 0.7 whose startup current is tested
below, the two ionospheric arcs span 198 and 236 km; their nearest
sampled distances along the sphere to a separating footprint are 37
and 42 km. Across all twelve ribbons, refining the sampling changes
the minimum distances by at most 4.2 km. These are **boundary**
distances, not distances to the sheet everywhere in the volume.
The sheet's integrated strength matters to these observables even
though its pointwise thickness is not predicted. See
``coupled-physical-ribbon-sizes-and-separator-distances-20261118.json``.

The early discrepancy also survives deliberately removing **all** small
horizontal scales. On the finer mass, compare the actual lower magnetic
change over 0--0.5 s with minus the time-integrated electric curl, on
the whole sphere, retaining only degrees 1--24. The RMS differences are
0.0939, 0.0393, 0.0161 and 0.0139 pT at 16, 20, 24 and 28 response
directions. The last is 4.35% of a small 0.318 pT field change; the two
magnetic integration rules differ by 0.00045 pT there. Through degree 80
the corresponding 28-direction mismatch is 0.0695 pT (16.7%).
These are resolved field errors, not point values at a singularity.
They do not by themselves identify which source drives the error:
a sheet's magnetic field is not confined to the sheet. See
``coupled-endpoint-interval-convergence-n028-20261118.json``.

There is a direct test of whether part of this error comes from the time
response rather than the sheet shape. Keep the finer magnetic energy,
equilibrium, forcing, boundary laws and all spatial current and potential
bases unchanged. Add just one response pattern to the 28 used to evolve
the step: the initial rate predicted by the 32-direction solve with the
coarser magnetic energy. No measured voltage selects its amplitude.
Solve the step again with the finer energy, including the Hall work and
the measured equilibrium residual. The table gives the lower-sphere RMS
of the actual endpoint magnetic change plus the time-integrated curl of
the independently evaluated electric load, in pT.

========================  =========  ========  ========
Degrees 1--24             0--0.5 s   0.5--5 s  5--20 s
========================  =========  ========  ========
28 response patterns        0.01385   0.01917   0.00370
28 plus the initial rate    0.00724   0.00646   0.00496
========================  =========  ========  ========

For the first interval the actual magnetic change is 0.318 pT in both
runs. The early reduction is a change in a resolved *physical* test,
not a smaller denominator, a displaced probe or smoothing of the
interface. It is not uniform: the last interval is worse. Independently,
on the new history the current leaving 24 lower and four upper patches
balances the transported volume and separating-sheet current to within
0.182 mA and 0.018 microamps, respectively, across the four times.
Current continuity is not a replacement for Faraday or energy closure.
See ``coupled-cross-mass-actual-dynamic-boundaries-and-ribbons-L080-20261118.json``
and ``coupled-cross-mass-and-parent-actual-boundary-current-continuity-20261118.json``.

At observing degree 80, replacing the matched finite-band sheet (with
its upper image) and both own-boundary potential contributions by their
native integrals reduces the comparison to physical fluxes on identical
ribbons. With those contributions included in **both** histories, the
largest 0--0.5 s defect over the twelve ribbons changes from 61.9 to
9.67 mWb with the added response pattern; eleven of the twelve improve.
Distributed poloidal current and cross-boundary potential flux still
have a finite angular cutoff. Merely adding more ordinary response
patterns does not guarantee improvement: at observing degree 192 the
worst *current-only* initial-rate defect on the finer magnetic mass is
76.0, 55.1 and 63.8 mV at 24, 28 and 32 patterns, respectively. This
last comparison is not the total finite-time ribbon balance.

The first-interval improvement repeats at observing degree 192: on the
same twelve ribbons the maximum defect falls from 57.85 to 9.28 mWb;
the RMS falls from 24.67 to 5.05 mWb. Eleven ribbons improve. At this
degree the middle and last interval maxima also fall, from 68.48 to
33.25 mWb and from 20.25 to 12.09 mWb. The sheet representation is
identical in this comparison: the change is in the space used to
evolve the magnetic state. It is not a demonstration of convergence
at every time or spatial degree. For example, keeping the added
startup pattern and increasing the ordinary response space from 28
to 32, the degree-80 interval maxima change from 9.67/38.76/8.08
to 8.70/36.06/9.87 mWb. At degree 192 the same refinement changes
the three maxima from 9.28/33.25/12.09 to **8.87/22.84/14.13 mWb**.
Eleven of twelve ribbons improve over the middle interval, but only
five improve in the last. See
``coupled-parent-and-enriched-actual-native-ribbon-faraday-L192-20261118.json``
and ``coupled-enriched-n032-native-ribbon-faraday-from-volume-L192-20261118.json``.

At the instant of the load change the magnetic state is still the
equilibrium. Its full energy rate is therefore the magnetic pairing of
that fixed field with the new rate, including all current--potential
cross terms. On the enriched history, evaluating this pairing with the
coarser magnetic operator gives a mismatch of 127 W against a net power
of 95.53 MW from independent integrals of both boundary loads. The
operators on the equilibrium were separately checked against direct
volume integrals. After switch-on the induced field also has self
energy; the equilibrium pairing alone no longer measures the total.
See ``coupled-parent-and-enriched-actual-native-ribbon-faraday-L080-20261118.json``
and ``coupled-parent-and-enriched-full-startup-energy-and-steady-cross-work-20261118.json``.

For 32 patterns plus the startup pattern, physical boundary work adds
44.83, 214.37 and 84.01 MJ over the same three intervals. Its difference
from the change in the *evolution operator's* magnetic energy is at
most 0.0024 J. This is a global work check, not an independent volume
energy measurement. It can pass despite the resolved local Faraday
errors above. See ``coupled-enriched-n032-evolution-energy-versus-independent-work-20261118.json``.

Conversely, a poorly converged **split** between volume and sheet
current need not imply poor convergence of their physical sum.
Integrate the actual outward FAC rate on lower patches on both sides
of the footprint, counting the sheet once. At longitude label 0.7,
leg 0, the finer 24-to-28-direction change is +13.077 A/s in the
sheet, -13.090 A/s in the cap and -0.022 A/s on the closed side:
only -0.035 A/s in total, against about 45.6 A/s. The two patch edges
are approximately 135 and 44 km from the footprint along matching
labels. This is a current comparison, not an electric voltage.
Nor does one footprint width describe a whole field line: in the
4.6-radian sector a cap line 0.127 km from the separator at the
ionosphere passes 48.2 km from it on the upper sphere. Both are
shortest distances along their respective spheres on the traced IGRF
geometry. See ``coupled-startup-physical-current-across-footprint-composite-apertures-20261118.json``
and ``coupled-conserved-cap-aperture-width-from-ionosphere-to-upper-sphere-20261118.json``.

We can now separate two errors on that patch. Hold the actual magnetic
rate, FACs and separating currents fixed, and solve the original scalar
boundary equations on the two spheres. No observed loop voltage enters
these solves. At magnetic degree 256 the 24- and 32-direction histories
originally give **−31.12 and +47.24 mV** at 0.5 s. After balancing
their scalar equations they give **+19.5468 and +19.5477 mV**.
At degree 192 the corresponding values are +20.1620 and +20.1637 mV.
The original sign reversal is a time-approximation effect. The remaining
finite-patch imbalance is not explained by it. On the finer observation
of the 32-direction history the signed terms are −825.83 mV of magnetic
flux rate and +845.38 mV of electric circulation. This is a diagnostic
at fixed rate, not another trajectory or a correction to apply during
evolution. See :ref:`igrf-fixed-rate-boundary-test`.

On the finer 24-direction trajectory the same diagnosis can be tested
against **all 206,249 spatial equations**, not just the scalar equations.
Keep the actual magnetic rate, or the actual endpoint change, and
recompute the electric loads at a state chosen from those equations
alone. On the fixed lower crossing:

====================  ===========  =====================  =======================
Observable            Actual       Work-compatible state  Independent sheet tail
====================  ===========  =====================  =======================
0.5 s (mV)               −67.687                  +7.609                   +7.605
5–20 s (mWb)             −50.231                 +13.609                  +13.603
====================  ===========  =====================  =======================

The independent sheet integral includes its upper magnetic image. The
alternate full-work solve changes these two diagnostic results by
0.019 mV and 0.023 mWb, respectively, more than the last difference
between columns. The sheet agreement is not an improvement to the *actual*
trajectory. See ``coupled-finer-work-compatible-flux-and-direct-electric-n024-20261118.json``.

The distinction is also visible without a crossing patch. Through
degree 80 on the entire lower sphere over 0--0.5 s, the finer
24-direction trajectory has a 0.10256 pT Faraday mismatch (23.60%
of its small normal-field change). At fixed magnetic change, using
the electric field from the full work-equation diagnostic reduces
this to 0.000157 pT. The lower magnetic integration rules themselves
differ by 0.00503 pT. The corresponding actual and diagnostic upper
defects are 0.266% and 0.00067%. Do not interpret the small diagnostic
values as a corrected time evolution or as a converged error bound.

There is a separate check on what the **changing gap currents** must
do. For specified normal magnetic rates on both spheres, first
continue the unique current-free field in the shell (nonzero harmonic
degrees). The remaining field has zero normal trace on both spheres
and carries all of the gap current. Its flux rate on a ribbon must be
minus the boundary electric circulation minus the flux rate of that
harmonic field. At switch-on both normal rates are independently known:
the lower load is unchanged and the upper driving increment is a rigid
rotation of the IGRF normal field. No magnetic rate or measured ribbon
flux is used to determine this target.

On the closed ribbon above, the starting electric circulation is
essentially zero. The imposed normals require +6.74630 V of magnetic
flux rate, so the currents must supply -6.74630 V. On the original
32-direction trajectory they supply -5.85243 V (toroidal) and
-0.93106 V (poloidal with zero normals), missing by -37.18 mV.
The poloidal term evaluated directly from volume and separating
currents agrees with subtracting the harmonic field from the observed
magnetic field to 0.00016 mV or better on all twelve ribbons and all
four times. The maximum startup current mismatch falls from 289.35
to 83.36 to 37.18 mV at 16, 24 and 32 time directions on the original
mass. On the last history it is still 37.99 mV at observing degree
192 and 37.18 mV at 256. This identifies a current-response error in
the measured band, not a failure of steady potential mapping or proof
of a continuum inconsistency. See
``coupled-independent-zero-normal-current-and-ribbon-target-n032-20261118.json``.

On the finer evolution mass, with the same twelve actual ribbons and
the same complete observation, increasing the time space from 16 to
24 reduces the worst **total** 0.5 s defect from 240.93 to 41.89 mV;
11 of 12 improve. At fixed 24 directions, refining only the evolution
mass instead changes that worst error from 34.24 to 41.89 mV. These
are distinct refinements; the latter is not by itself a remedy. See
``coupled-finer-n024-complete-ribbon-faraday-and-crossed-convergence-20261118.json``.

At 28 directions the actual 0.5 s lower-sphere error through degree
80 is 0.181% on the original mass and 1.95% on the finer mass.
The former is smaller than the 32-direction result at this instant:
convergence is not monotone at every time. A separate reciprocal
flux calculation compares the changing currents on the twelve
ribbons, without reading the boundary magnetic potentials. On the
finer mass, its maximum startup mismatch at observing degree 80 is
59.42 mV at 24 directions and 59.75 mV at 28; the worst ribbon
changes. Raising the poloidal observing degree to 192 changes that
comparison to **75.98 to 55.11 mV**; the RMS over the twelve ribbons
falls from 36.67 to 31.35 mV. Thus the apparent plateau at degree 80
is not independent of observation resolution. This is not the same
test as the 0.5 s boundary error.
A manufactured current of known flux verifies the radial Green
kernel, its transpose and the orientation. At the same angular band
the two independent volume reconstructions available at 24 (finer)
and 32 (original) reproduce all startup poloidal fluxes to within
0.17 mV and at degree 192 to within 0.019 mV. See
``coupled-physical-current-rate-across-time-and-spatial-refinements-L192-20261118.json``.

For **finite intervals**, reconstructing the current target from the
two electric curls needs another distinction. On either sphere the
tangential vector potential for a normal field rate
:math:`-\operatorname{curl}_S E` is minus the rotated-gradient
part of :math:`E` in the poloidal gauge. Its contribution on the
spherical arcs therefore cancels that part of the physical electric
circulation, leaving a gradient potential difference. On the curved
field-line edges the magnetic contribution does not vanish. For the
original 32-direction history over 0.5--5 s, raising the observation
band from 80 to 256 changes the current-sector balance by -236.46 mWb
on its most affected ribbon. The signed changes are -237.27 mWb on
the boundary arcs, +0.735 mWb on the field-line edges and +0.078 mWb
from the currents. This diagnoses a cutoff effect in that *interval
diagnostic*, not a correction to the actual physical ribbon balance.
See ``coupled-interval-current-target-boundary-arcs-versus-field-line-edges-20261118.json``.

The arc term can instead be evaluated without truncating its electric
curl: project the physical electric field onto surface gradients on
each complete sphere, then take the scalar difference between the
actual arc endpoints. This does not make the total field electrostatic.
With 96 meridional intervals, Fourier order 80 and magnetic observing
degree 256 on the remaining terms, the maximum current-sector mismatch
over 0.5--5 s is 4.52 mWb on the original 32-direction history. Using
the truncated electric curls on the same history gives 36.11 mWb.
On the finer 24-direction history the corresponding values are 35.52
and 42.66 mWb. Changing the gradient trial from 64 to 96 intervals
(Fourier order 64 to 80) changes any of these middle-interval voltages
integrated in time by at most 0.14 mWb. Raising the integration rule at
fixed trial reproduces both reported maxima to better than 0.000001 mWb;
the separate 192-interval, order-96 trial gives 4.519 and 35.525 mWb.
These are conditional tests of
the current contribution, not substitutes for observing the **total**
Faraday balance on the unmodified trajectory. See
``coupled-native-gradient-interval-current-target-q008-n032-n024-20261118.json``.

The reverse test keeps the *actual state* fixed. On the original mass,
increasing the time basis from 24 to 32 changes the 0.5 s crossing
defect by +78.36 mV. Evaluating the larger basis's magnetic rate at
the unchanged smaller state contributes +23.13 mV. The different state
the larger solve reaches contributes +55.23 mV. At the initial instant
the states coincide; all +182.43 mV of the change comes from the rate.
This new rate component is orthogonal, in the evolved magnetic energy
form, to the smaller trial. It therefore need not register as an energy
error even when it changes a local flux. See
``coupled-nested-rate-versus-state-faraday-20261118.json``.

The spatial remainder can now be **predicted from the magnetic sources**.
On the 32-direction control the separating-sheet flux above the degree-192
cutoff contributes +20.1634 mV, including its upper magnetic image.
The change in the remaining observed magnetic terms contributes −0.6160 mV.
Their sum predicts the measured +19.5477 mV without using its electric
circulation. Across all 24 lower patches at 0.5 s the prediction misses
by at most 0.0012 mV. When both physical fields are filtered through
degree 192 the signed defect on that patch is only +0.00017 mV; it grows
to +11.19 mV by degree 256. The lower whole-sphere degree-80 defect on
this fixed-rate control is 0.000123% of the magnetic-rate RMS. This is
**not** the degree-80 accuracy of the unmodified trajectory below.
The sheet does not explain every ribbon or the entire volume field.
See :ref:`igrf-poloidal-sheet-cutoff`.

The same cutoff explains the change in the **energy rate of the actual
trajectory**, independently of the fixed-rate scalar controls. At 0.5 s
on the original 32-direction trajectory, the complete energy observer
changes by +116.450 W from degree 192 to 256. Direct integration of
the added poloidal band, with sheet, distributed-current and potential
cross terms, gives +116.314 W. This identifies the source of the
observer change. It does not eliminate the finer observer's +116.459 W
imbalance on that trajectory.

This energy discrepancy also survives a finite-time test. On that same
original 32-direction trajectory, compare the independently reconstructed
endpoint energies with the signed work integrated on both spheres.
Across 0–0.5, 0.5–5 and 5–20 s the energy defects are +0.004, +0.040
and +0.142 J at magnetic degree 192, but **+60.9, +354.9 and +223.3 J**
at degree 256. The latter are 1.36, 1.66 and 2.66 parts per million of
the magnetic energy gained. This is small for total energy but does not
bound a voltage on an individual ribbon. See
``coupled-physical-interval-energy-old-n032-20261118.json``.

There is also a test on the spatial scales of a degree-80 simulation:
retain the signed Faraday coefficients through degree 80 on each whole
sphere before taking their RMS. At 0.5 s, increasing the temporal
space from 24 to 32 directions reduces the defect from 2.89% to 1.02%
of the normal-field rate below, and from 0.0782% to 0.0386% above.
Both magnetic observation cutoffs give the same numbers to this
precision. This is not a bound at the separator. At the instant of the
upper driving step the lower electric curl is essentially zero; the
absolute lower degree-80 rate should then vanish up to the steady
defect. Its spurious RMS falls from 0.326 to 0.116 pT/s, not to zero.

The finer magnetic mass has now been tested on **evolved** states, not
only on the sheet contribution. At 0.5 s the following are total
degree-80 Faraday defects, as percentages of the respective normal
magnetic-rate RMS. Only the evolution's poloidal magnetic band and its
associated quadratures change between columns.

===================  ==================  ==================
Time directions      Lower (192 / 256)   Upper (192 / 256)
===================  ==================  ==================
8                    73.84 / 73.84       17.88 / 17.88
12                   36.86 / 36.86       3.306 / 3.307
16                   20.46 / 20.46       0.9272 / 0.9274
20                   11.07 / 11.09       0.3156 / 0.3158
24                   2.890 / 4.726       0.0782 / 0.0971
===================  ==================  ==================

The magnetic side integrates the two endpoint Green kernels directly on
the distributed and sheet current rates, then continues the observed
potentials. It does not use the electric field. On the original
32-direction trajectory this reproduces the full-volume magnetic-rate
coefficients through degree 80 to within 0.00038 pT/s RMS below and
0.000015 pT/s above. Applying the same degree-80 filter to the two sides
on the narrow lower crossing patch gives −187.75 / −187.79 mV at 12
directions. Thus extending the magnetic band did **not** fix the early
resolved error at fixed time resolution. This does not negate the
independently measured sheet tail on an *unfiltered* patch. The matched
two-rule results, individual signed terms and all 28 filtered patches
are in ``coupled-resolved-early-boundary-validation-20261118.json``.
The matched 16-direction result is in
``coupled-resolved-matched-n016-L080-r064-20261118.json``. Its finer
trajectory gives 1.90% / 0.819% below / above at 5 s and 1.75% / 0.501%
at 20 s. At 20 directions the finer run gives 0.509% / 0.142% at 5 s
and 1.13% / 0.210% at 20 s. These are boundary measurements, not
gap-ribbon or energy tests.
The independent degree-256 **volume** reconstruction of the finer
**16-direction** trajectory reproduces its degree-80 normal rates on both spheres
to within 0.000004 pT/s RMS at all four times. Over three interior
shells, the difference between the magnetic curl and independently
integrated volume and sheet current is below 0.000028% in the full
band, for both states and rates. Neither result removes the measured
Faraday defect. See
``coupled-refined-mass-volume-endpoint-current-energy-n016-20261118.json``.

The finite-time comparison uses the **difference of the magnetic fields
at the two endpoints**, not an integral of the ODE's magnetic rate. On
the finer 16-direction history, through degree 80, the lower RMS defects
are 0.250, 0.514 and 0.367 pT on 0–0.5, 0.5–5 and 5–20 s. These are
48.21%, 3.49% and 1.15% of the respective normal-field changes; the
upper values are 1.37%, 0.715% and 0.434%. The first lower increment
is only 0.519 pT RMS. A small absolute error is not a small relative
error in this startup test. The two evolution mass choices give almost
the same early result. See
``coupled-paired-volume-interval-boundary-Faraday-n016-20261118.json``.
At 20 time directions the first-interval lower defects are 35.38% and
35.41% for the two mass choices. At 32 directions on the original mass
the three lower defects are **4.50%, 0.0522% and 0.0202%**, or 0.0178,
0.00775 and 0.00643 pT. The upper defects are 0.0830%, 0.00948% and
0.00649%. Thus the early transient improves on actual histories but is
still the least accurate interval. See
``coupled-endpoint-interval-convergence-n016-n020-n032-20261118.json``.
At 24 directions on the original / finer mass the first lower interval
gives 19.50% / 23.60% (0.0826 / 0.1026 pT); the next two intervals
give 0.850% / 1.171% and 0.0787% / 0.184%. In the finer case the two
magnetic quadratures differ by 0.0050, 0.0088 and 0.0032 pT. These
changes are smaller than the actual Faraday errors but not negligible
as a reference for a much smaller diagnostic residual. See
``coupled-endpoint-interval-convergence-n024-20261118.json``.

The original 24-direction result survives an independent magnetic check:
normal-field increments from the reconstructed 3-D field agree with the
boundary Green integrals within 0.000007 pT RMS through degree 80 on
both spheres. They still give the 19.50% lower startup defect. See
``coupled-original-volume-physical-gates-n024-20261118.json``.

How large is that defect in a magnetic-energy norm? Keep the measured
electric circulation fixed. The harmonic field with the two observed
normal defects has the least magnetic energy of any solenoidal correction
with those traces: its inner product with every zero-normal correction
vanishes by integration by parts in the gap and lower ball. On the
original evolution, through degree 80 over 0–0.5 s, this minimum is 1.96, 0.489 and
0.0271 J for 20, 24 and 32 time directions. At 32 directions, harmonics
through degree 8 account for 28% of that minimum, so the defect remains
measurable on broad spatial scales. Independent radial volume integration
agrees with the surface formula to relative precision better than
:math:`3\times10^{-13}`. This is the squared norm of a *hypothetical
field correction*, not an error in the trajectory's energy balance and
not evidence that the electric circulation is exact. See
``coupled-observed-normal-faraday-energy-floor-20261118.json``.

The unfiltered lower crossing gives a useful counterexample to treating
the sheet-tail change as the change in the whole result. At 0.5 s and 12
time directions its total signed defect is −384.85 / −389.95 mV for the
old / finer mass, using the same degree-256 distributed-current observer.
At 16 directions the finer run gives −253.03 mV on that same patch: an
improvement with time resolution, but still a substantial signed defect.
At 20 directions the original / finer magnetic masses give
−140.60 / −149.21 mV. For the latter, the independently observed
magnetic flux rate is −821.70 mV and electric circulation is +672.49 mV.
The finer mass does not monotonically improve this observable. We can
test *why* at the fixed benchmark times, without selecting zeros of the
time error: take its initial in-band amplitude, evolve it with the last
time-coordinate rate, and independently add the sheet flux above the
evolved band. At 0.5 s on the finer run this gives −157.14 + 8.12 =
−149.02 mV, against −149.21 mV measured. At 5 and 20 s it misses by
0.105 and 0.029 mV. No later voltage sets a parameter. This explains
the time pattern on this patch; **it does not correct the trajectory**.
See ``coupled-fixed-time-crossing-error-mechanism-n020-20261118.json``.
At 24 directions the actual 0.5 s unfiltered defect is −31.12 / −67.69
mV for the old / finer mass. On the finer trajectory the integrated
absolute tangential electric jump on this crossing is just 0.206 mV;
the patch current-continuity error is 0.761 mA. Over the final 5–20 s
interval the signed flux defect is +0.00428 / −0.0502 Wb, not a
monotone improvement. The voltage quadrature changes this result by
less than 0.000001 mWb. See
``coupled-fixed-patch-and-ribbon-interval-voltage-n024-20261118.json``.

The measured integral of the absolute tangential electric jump on the
actual crossing segment at 16 directions is only 0.1374 mV (0.0544%
or less of the corresponding defect).
This excludes the local jump as the main additive term, not errors in
the solution on either side.
On the same finer trajectory a separate check on 60 loops in three
interior shells gives a largest Ampère mismatch of 0.788 / 0.111 mA
at the two shell resolutions, across all four times. At 0.5 s the
finer mismatch is 0.00942 mA at worst, for 679 A RMS enclosed. This
tests magnetic circulation against transported volume **and** sheet
current; the toroidal field is not inferred from that loop integral.
The sheet and distributed FAC responses change in opposite directions.
There is also a temporal diagnostic that changes neither trajectory:
choose the first zero of the last time-coordinate rate in each of the
intervals 0.5–5 and 5–20 s, *without inspecting any field observation*.
Evaluate both histories at both sets of times. At the **same** time
1.545280 s, the defect falls from +15.96 to +6.71 mV; at 8.683196 s,
from +3.50 to +1.45 mV. At the finer run's own zeros the observed
+6.73 / +1.42 mV agree with its sheet flux outside the evolved band.
These are successful tests of the proposed error mechanism, not
convergence at the fixed validation times or a ribbon/energy result.
See ``coupled-physical-root-Faraday-crossed-mass-observers-20261118.json``.

The time-profile test on the two spheres does **not** transfer unchanged
to the gap. On the original 32-direction trajectory, at 0.5 s, the
largest ribbon defect unexplained by that profile is 0.418 mV with
the sheet kept at the evolution's degree 192 and 8.12 mV with the
direct sheet field substituted. The complete physical result still
includes that field. The independent prediction for the finer run
uses only its sheet-current history, not its observed electric voltage.
At 16 directions it predicts a +7.64 mV sheet contribution to the
cap aperture at longitude label 0.7 rad and apex bounds 1.5125–1.575
at 0.5 s; the longitude-oriented aperture on that cap gives −3.08 mV.
These are not predictions for the total voltage. The largest change
on any of the 12 loops at 0.5 s was 0.00321 mV between the two finest
native sheet quadratures and 0.000134 mV between the finite-band
perimeter orders 96 and 192.

A stronger time diagnostic holds the magnetic rate fixed and obtains
a boundary-law state from **all** the spatial work equations, including
current and both potential rows. Neither the loop voltage nor its flux
is used to choose this state. On the original 24-direction trajectory,
at its evolved magnetic cutoff of 192, the worst 0.5 s defect on the
twelve ribbons drops from 34.44 to 7.06 mV. On that worst ribbon the
independently predicted sheet flux above degree 192 is +7.13 mV. After
accounting for the sheet, the largest unexplained magnitude across all
ribbons is 0.409 mV. At observation degree 256 it is 3.75 mV if only
the sheet above 256 is removed: the higher measured band is **not**
in the degree-192 evolution. These are diagnostics of the sources of
error, not residuals of improved trajectories or uniform accuracy bounds.
The quadrature changes are recorded per physical path in
``coupled-gap-ribbon-time-and-sheet-attribution-n024-20261118.json``.

At 16 directions both magnetic masses now have a complete comparison:
every ribbon has two native potential contributions, the current-derived
toroidal flux, and the direct sheet with its upper image. The worst
0.5 s defect is 241.41 / 240.93 mV for the original / finer evolution
mass. The corresponding three interval maxima are 0.19775 / 0.19746,
0.40732 / 0.40821, and 0.28939 / 0.28889 Wb. Increasing the spatial
cutoff alone does not resolve this error. On the finer trajectory the
0.5 s work-compatible maximum is 7.568 mV. The predicted sheet on that
ribbon is +7.641 mV; after subtracting the signed sheet contribution,
the largest remaining magnitude on any ribbon is 0.163 mV. This is
a diagnostic on a fixed rate, not a passed time-dependent benchmark.
See ``coupled-complete-native-ribbon-mass-comparison-n016-20261118.json``
and ``coupled-finer-n016-native-ribbons-by-reciprocity-20261118.json``.

Do not use the global RMS alone as an accuracy claim for these ribbons.
On the finer 16-direction run at 0.5 s, the RMS relative to the
induced electric path scale is 0.202%. On the ribbon with the largest
absolute defect, the error is 62.2% of that ribbon's own induced path
scale. Its signed induced circulation and magnetic rate are +0.275 and
−0.516 V; the mismatch is not a steady-reference offset. The original
24-direction run has an RMS of 0.0281% and the original 32-direction
run 0.0117% under the same definition. For local accuracy use the
individual physical scales and both signed terms in
``coupled-total-reference-response-native-ribbon-scales-20261118.json``.

The endpoint test separates observation from evolution. On the
*same* 24-direction history, keep the traced legs, physical electric
loads, current-derived toroidal flux and both boundaries' own scalar
fields fixed. Refine the remaining poloidal magnetic reconstruction
from degree 192 to 256, together with its radial and source quadratures.
At 0.5 s the worst upper-load mismatch changes from 0.0573 to
0.1383 microvolts per metre; the worst closed-leg mismatch changes
from 0.0539 to 0.1827. At 32 directions the same cutoff change gives
0.0445 to 0.1228 at the upper load and 0.0273 to 0.1256 on closed
lines, also in microvolts per metre. These numbers are **before**
replacing the sheet's harmonic expansion. Increasing the temporal space
improves the finer results, but does not make the smaller degree-192
errors converged pointwise results. Within each history only the
magnetic observation changes, not the time integration, boundary law
or physical probe locations.

On the 24-direction history, integrating the three poloidal source fields locates the
dominant change at the two most affected probes: the gap FACs and
separating sheets contribute +0.145 and +0.131 microvolts per metre
along net changes of +0.142 and +0.129. The two boundary potentials
and own-boundary corrections account for the signed remainder. Across
all these probes, the change in the current-field contribution from
degrees 1--192 is below 0.000005 microvolts per metre. The new
degrees 193--224 and 225--256 supply the change, with the same sign
at both most-affected probes. This isolates an angular reconstruction
tail; it does not mean that the currents changed, or that the tail
above 256 is negligible.

The two contributions to that current field can also be separated.
At the most affected cap and closed probes the two traced, zero-width
current sheets account for 0.1334 and 0.1256 microvolts per metre
of the 0.1454 and 0.1311 added by the current field. The distributed
FACs account for the remainder. The effect survives finite-area
averaging: on the lower and upper patches most sensitive to the
magnetic refinement, the sheet contributes -12.42 and +1.92 mV to
net changes of -13.18 and +1.93 mV. These are signed changes between
two cutoffs, not estimates of the error above the higher cutoff.

There is now a direct check of that explanation. Keep the *same* saved
rates, field lines and electric loads, but integrate the separating
sheet's poloidal magnetic field without a harmonic cutoff. Subtract
each observer's original sheet field first, including its upper magnetic
image. At 32 temporal directions and 0.5 s, the largest change in a
signed electric-field vector between magnetic degrees 192 and 256 falls
from 0.142 to 0.0082 microvolts per metre at cap endpoints, and from
0.129 to 0.0136 on closed lines. Refining the direct sheet integration
itself changes these vectors by less than 0.00023 microvolts per metre.
Yet the largest mismatches with the actual boundary or conjugate field
at degree 256 are still 0.127 and 0.135 microvolts per metre,
respectively. From 24 to 32 temporal directions the cap maximum grows
and the closed maximum falls slightly. The sheet explains most of the
cutoff dependence on these probes, **not** most of the remaining physical
mismatch. On the twelve finite-width ribbons the worst 0.5 s change
between cutoffs falls from 3.735 to 0.707 mV on the 32-direction
history. The two finest direct sheet quadratures differ by only
0.00324 mV, while the worst Faraday defect is 12.07 mV at degree 256.
The smaller pre-replacement maximum of 9.28 mV was not a more accurate
result. These checks do not change or validate the evolution equation.

Integrating the sheet field directly across all 24 lower patches now
separates that magnetic-observation error from a change in the solved
history. At 0.5 s the 24-to-32-direction refinement reduces the RMS
Faraday defect from 21.7 to 16.8 mV, but increases the maximum from
43.0 to 47.9 mV. On the narrow crossing patch that changes sign, the
electric circulation changes by +100.3 mV and the lower-potential
flux rate by -22.1 mV; the direct sheet contribution changes by less
than 0.4 mV. The corner integration therefore does not explain the
reversal. This does not establish uniform or full-model convergence.

Testing the two sides of the scalar evolution against independently
observed physical fields now locates part of the error. On resolved
smooth windows the electric and magnetic terms agree separately to
nanovolts; their nonzero sum is already present in the reduced time
solution. On the sharp crossing patch, 50.45 mV of the 78.36 mV
change occurs inside the degree-192 band; 27.91 mV is the change
at the sharp edge beyond that band. The same-history complete magnetic
energy balance at the finer observer is within 127.4 W of boundary
powers between 0.932 and 95.53 MW. See :ref:`igrf-local-work-test`
for the signs, independent tests and limits of those conclusions.

A separate paired re-solve refines these poloidal and mixed energy
terms *inside* the evolution equation. It retains all 206,249 state
variables, the same initial equilibrium, and the same load step.
The rebuilt relative steady-work residual is ``5.04e-11``. The decisive
comparison is between the two resulting histories using identical
observations; until it is made, the endpoint experiment cannot say
how much the evolution itself changes.

The current initialization is
``joined-full-work-steady-20261117``, a solver-only correction of
``joined-angle-tail-p64-cap56-20261116``. It retains the previously
identified omitted meridional current directions: closed/cap degrees
64/56 replace 56/48, with 21,621 instead of 18,781 current coordinates.
Both boundary potentials, all FACs and independent separating sheets
are re-solved. Geometry, scalar/source spaces, longitude orders and
physical load laws are unchanged. This is a targeted causal refinement,
not a simultaneous refinement of every approximation.

The correction uses the same full boundary-work operator as the dynamics,
with both independent potentials retained. Its recomputed residual is
``5.00e-11`` against the original ``1e-10`` target. This fixes the
initialization gate exposed by improved solver scaling; it does not
change the equations, geometry, loads or spatial resolution.
Independent lower/upper surface-loop maxima decrease from
11.75/0.0436 to 1.16/0.00270 nanovolts. The thirty apex-ribbon RMS
decreases from 0.299 to 0.238 microvolts, but the worst ribbon increases
from 0.712 to 0.803 microvolts. Both outcomes matter: the tighter solve
does not establish uniform spatial convergence.

The separate longitude-varying ribbon control also checks the corrected
state. Its maximum/RMS defect falls from 1.663/0.635 to 0.151/0.0688
microvolts on thirty matched paths. The maximum path-quadrature change
across both ribbon directions is below ``2.5e-13 V``.
This is independent evidence for the tighter steady solve, not dynamic
Faraday acceptance or a bound on the remaining current-space error.

Pointwise steady mapping provides a separate check against cancellation
inside those integrals. At thirty labels, the closed-leg endpoint
relative L2 mismatch decreases from ``9.08e-7`` to ``7.64e-9``. The
two upper-load comparisons remain about ``2e-7``; their worst absolute
mismatch is ``7.41e-11 V/m``. These finite-point checks do not certify
the exact singular interface or dynamic induction.

The broader ``corrected-steady-domain-mapping-20261117.json`` samples
both regions on 32-by-64 and 64-by-128 field-line-label grids. The
fine-grid relative endpoint mismatches are ``1.86e-8`` on closed lines
and ``4.94e-8``/``4.92e-8`` on the two caps. The worst absolute
mismatch is ``3.08e-11 V/m``. This broadens spatial observation of
the same steady solution; it is not a re-solve or a check at the exact
separator, poles or bottom tangent line, which are explicitly excluded.

The separate ``corrected-steady-domain-curl-20261117.json`` integrates
physical boundary electric fields around 576 fixed rectangles across
the same regions. Its largest circulation is ``5.50e-9 V`` below and
``1.70e-11 V`` above. Doubling both path orders changes these voltages
by much less than the remaining defects. These are independent steady
Faraday checks, not matrix residuals or tests of dynamic induction.

Fresh full-state dynamics starts from this corrected equilibrium.
The complete magnetic operator and sixteen-direction trajectory have
finished; all intermediate checkpoints are preserved. Their initial
magnetic state is continuous to roundoff, but the full-space ODE defect
is not converged. Independent magnetic, boundary, current and Faraday
observations are complete on the four-, eight- and sixteen-direction
histories, using identical physical paths and observation controls.
Eight-to-sixteen refinement decreases the worst sampled ribbon defect
from 14.09 to 0.556 V and boundary-patch defect from 2.779 to 0.623 V.
All four sampled-time maxima improve in that comparison. The earlier
four-to-eight comparison was nonmonotone; neither comparison establishes
convergence throughout the interval or bounds spatial error. The
numerical evolution sources remain frozen.

``coupled-projected-dissipation-n016-20261117.json`` separately checks
the saved projected homogeneous operators. All tested dimensions
4, 8, 12 and 16 have positive magnetic energy and dissipative symmetric
work. The sixteen-direction decay rates have positive real parts,
with corresponding timescales 2.42--70.0 seconds. This supports
passivity of the tested projection, not full-space stability, temporal
accuracy or a physical gap-transit-time approximation.

The same run is now continuing from its sixteen saved response
directions toward thirty-two, with unchanged inputs and tolerances.
The repeated steady gate returns the same ``5.00e-11`` residual.
``coupled-temporal-continuation-n032-20261117.json`` records the
continuation and its automatic same-trajectory temporal, magnetic,
Faraday and current observations. No corrected instantaneous state
replaces the original initial condition.

In the eight-direction observer's retained degree-192 band, three
off-node radii give a maximum relative Ampere defect of ``1.05e-7``
across states and rates; the boundary-current moment mismatch is at
most ``1.59e-10`` relative. Scalar values and gradients agree to
``4.51e-13`` relative. These checks constrain reconstruction and
source-integration errors in that band, not its omitted harmonics or
temporal error. The finite-band energy rate is 0.166--0.295 percent
below the fuller evolution operator's work. Completing its scalar and
toroidal self sectors reduces the eight-direction energy-rate plus
boundary-power imbalance to 0.00812--0.00956 W, against rates of
0.935--95.5 MW. This separate accumulation shares numerical primitives
with the mass, and still retains finite-band poloidal/mixed terms.
The matching sixteen-direction baseline energy check has also finished:
its balance is 0.00812--0.00956 W against rates of 0.932--95.5 MW.
Refining the remaining finite-band contribution from angular/radial
192/128 to 256/192 changes those rates by 2.07--127.34 W (1.33--2.23
parts per million). This is a measured refinement difference, not a
certified tail bound or a re-solve with refined mass. Native auxiliary
energy refinement remains separate. Global power agreement alone does
not certify local Faraday.

The energy pairings of all eight saved states/rates are nearly
linearly dependent (normalized condition about ``9e15``); their
generalized refinement eigenproblem fails. No rank filter is applied.
The explicitly separate span of the initial state and the rates at
0, 5 and 20 seconds has condition 373 and relative quadratic-energy
changes between ``1.90e-8`` and ``9.23e-6``. These narrower diagnostics
are recorded together in ``coupled-energy-span-refinement-n016-20261117.json``.
They do not bound the full evolving trial space. The finer native-energy
observation on the same sixteen-direction history is running separately.

Fixed-trajectory controls have also isolated magnetic observation
errors: direct shell flux and boundary-potential identities remove
large parts of the discrepancy introduced by a finite harmonic
reconstruction. Their remaining error controls are explicit, and they
do not change the trajectory or loads. The same controls are now
complete at baseline on the sixteen-direction history. Lower/upper
potential auxiliary refinement changes the tested fluxes by at most
162/51.4 nanovolts. The completed toroidal auxiliary and radial
refinements change ribbon flux by at most 79.0 and 32.7 microvolts,
respectively; the original history's full ribbon maximum remains
0.574 V.
Combining native toroidal flux with
each potential's own boundary arc reduces the component not sharing
the unmet temporal equation's time profile from 180 to 0.175 millivolts
at worst. The **total** maximum remains 0.574 V; this diagnostic
decomposition is not a correction to the trajectory or an accepted
Faraday residual. The interior poloidal field still uses a finite
harmonic representation. A coordinated 192/128 to 256/192
angular/radial reconstruction, with finer source and boundary quadrature,
and its Faraday observation have finished on this same history.
The initial maximum patch defect worsens from 0.623 to 0.676 V;
the maximum ribbon defect changes from 0.556 to 0.549 V. These are
not uniformly improving results. Signed comparisons and the separate
path-quadrature changes are preserved in
``coupled-completed-observation-controls-n016-20261117.json``.
These controls support separating
temporal error from observation error, not subtracting either from
the physical acceptance checks. See :ref:`igrf-validation-plan` for
the complete signed comparisons and limitations.

A separate control fixes the initial magnetic rate and solves the
unchanged full work equation for a compatible state. Independent
lower/upper patch defects then fall to 91.1/3.26 microvolts, and the
ribbon maximum is 0.369 millivolts after toroidal refinement. No
Faraday observation is fitted. This supports a temporal/observation
error diagnosis, but it changes the state substantially in solver
coordinates and does not preserve the original initial condition.
It is not a repaired time history or full-model validation.

The subsequent ``coupled-native-poloidal-band-control-n016-20261117.json``
holds the native toroidal flux and own-boundary potential arcs fixed,
then refines only the remaining poloidal reconstruction from 192/128
to 256/192. The compatible snapshot's worst defect increases from
0.369 to 4.18 millivolts. The original trajectory's maximum remains
about 0.574 V. Boundary-arc quadrature changes are below ``1e-15 V``.
Thus the small compatible-snapshot result is not a converged error
estimate. The fixed mass and refined observation differ; matching
magnetic-operator refinement remains necessary after temporal
convergence, without replacing the initial state or fitting a voltage.

Two subsequent fixed-history controls localize this change. On the
worst cap longitude ribbon, the current-generated poloidal field
contributes -4.172 millivolts, while the remaining pure-potential
change is -5.18 microvolts. Observing only degrees 193--256 of the
fine current field reproduces the current change within 27.3 nanovolts
at the initial time; that remainder includes the changes to radial
and source integration in the retained degrees. Both controls retain
the compensating upper potential. Path quadrature is separately
converged. This identifies angular current-field truncation on this
ribbon, not an error bound for the omitted tail or validation of the
dynamic history. See ``coupled-poloidal-sector-split-n016-20261117.json``
and ``coupled-poloidal-angular-band-n016-20261117.json``.

The ribbon observer now reports the same physical electric scale as
the surface-patch observer: ``sqrt(L * integral |E_t|^2 ds)``. For a
ribbon, ``L`` includes its two boundary arcs, not the field-line legs
whose electric circulation vanishes by ideality. Total, pre-step and
response scales are separate; no floor is applied to a zero response.
``coupled-ribbon-electric-scales-n016-20261117.json`` reproduces every
saved electric circulation exactly. On the unchanged finite-band
sixteen-direction history, the maximum ribbon defect divided by its
local total-field scale is 5.88, 2.42, 0.535 and 0.0623 percent at
0, 0.5, 5 and 20 seconds. These scales do not replace absolute errors,
full-ODE convergence or magnetic-tail controls. In particular, the
closed-line initial response has zero electric scale while its magnetic
flux-rate defect is nonzero. The reporting change does not alter the
frozen evolution or make that history acceptable.

Whole-boundary weak Faraday moments now complement these local paths.
The observer directly evaluates each boundary load and uses

.. math::

   \langle Y,\operatorname{curl}_S\mathbf E\rangle_\Omega
   =-\frac{1}{r}\langle\widehat{\mathbf r}\times
       \nabla_\Omega Y,\mathbf E\rangle_\Omega.

This distributional derivative includes interface jumps; it is not a
derivative of the smooth regions alone. The resulting coefficients
are compared with the independent normal magnetic rates, using all
retained harmonics and nested-band RMS diagnostics. The manufactured
jump test and complete observer workflow pass in the 91-test
``coupled-weak-faraday-contracts-20261117.xml`` suite. Meridional
quadrature refinement at fixed longitude sampling remains distinct
from spatial trial, magnetic and temporal convergence. These are
resolved weak moments, not a pointwise curl norm at a singular curve.

The completed sixteen-direction check is
``coupled-whole-boundary-faraday-n016-20261117.json``. Doubling
meridional quadrature from 12 to 24 changes the resolved curl RMS by
at most ``2.04e-23 T/s`` at the four saved times. The initial lower
and upper Faraday defects are still ``9.22e-13`` and ``9.00e-14 T/s``.
Thus that quadrature error cannot explain the observed discrepancies;
the separate 640-to-960-longitude control changes the curl RMS by at
most ``4.70e-23 T/s``. Both boundary-integration controls therefore
exclude quadrature as the dominant cause in this resolved band.
Omitted harmonics are not bounded by those comparisons. The longitude
report is ``coupled-weak-faraday-longitude-n016-20261117.json``.

For this upper-drive-only step, the magnetic state and lower load are
unchanged initially. The independently evaluated initial lower curl is
``3.28e-22 T/s`` RMS through degree 192, consistent with the pre-step
equilibrium, whereas
the approximate ODE gives a nonzero lower normal magnetic rate. Its
convergence to zero is a direct test of the refined temporal response,
not an initial condition to impose or a reason to alter the load.

Would an imperfect steady solve have drifted even without the step?
Writing :math:`r_s=Ws+f` for the residual of the saved equilibrium,
the unchanged-load displacement satisfies :math:`H\dot y+Wy=-r_s`,
with :math:`y(0)=0`. Evolving that measured residual in each of the
seven tested response spaces gives an initial drift below two parts
in a billion of the driven rate in its magnetic norm. All seven stored
initial states reproduce the same equilibrium to better than
:math:`1.2\times10^{-14}` in scaled coordinates. This tests a discrete
equilibrium, not pointwise stationarity on every singular interface.
See ``coupled-unchanged-load-equilibrium-drift-and-startup-20261118.json``.

An accurate initial state does not imply an accurate initial derivative.
For a decay mode :math:`Wv=\lambda Hv`, building response patterns by
applying :math:`W^{-1}H` weights the mode by :math:`1/\lambda`, whereas
its derivative weights it by :math:`-\lambda`. Fast responses can
matter at switch-on even when a few slow patterns describe late times.
The exponential is exact for the projected equations, not for every
spatial degree of freedom.

There is an analytic target for this benchmark's initial normal rates.
The prescribed upper velocity is a geographic rigid rotation,
:math:`\mathbf v=v_0\widehat{\mathbf z}\times\widehat{\mathbf r}`,
with :math:`v_0=100\,\mathrm{m/s}`. For a drive multiplier changing
from one to :math:`\gamma`, continuity of the initial magnetic state
and surface Faraday give

.. math::

   \dot b_r(R_I,0^+)=0,\qquad
   \dot b_r(R_M,0^+)=-(\gamma-1)\frac{v_0}{R_M}
       \partial_\varphi B_{0r}(R_M).

Here :math:`R_M` is in metres and longitude is in radians. This is a
boundary-normal statement, not zero initial FAC or tangential-field
evolution. The upper target contains only degrees 1--13 of the fixed
IGRF background. Its Fourier derivative is evaluated analytically,
independently of the simulated electric curl or magnetic rate.
``coupled-analytic-initial-normal-rate-n016-20261117.json`` gives an
upper target RMS of 5.024 pT/s. On the old sixteen-direction history,
the upper normal-rate error is 0.0900 pT/s and the lower error is
0.922 pT/s. Even the lower degrees 1--13 contain 0.157 pT/s error;
the discrepancy is not confined to unresolved fine interface features.
The separately observed change in upper electric curl agrees with
the analytic target to ``2.66e-23 T/s`` RMS through degree 192. The
pre-step steady curl is separately retained, not silently set to zero.
These targets diagnose the computed response without replacing any
rate. They use neither time differences nor displacement current.

``coupled-whole-boundary-attribution-n016-20261117.json`` compares the
signed coefficient defects with the independently obtained full-ODE
residual's time profile. The orthogonal remainder is 0.0238 percent of
the lower defect norm and 0.1445 percent above, through degree 192.
These norms use the four saved samples, not a time integral. This
strongly associates the dominant boundary error with the unfinished
temporal approximation; it does not prove the remainder is harmless
or bound an error sharing the same profile. All total defects and
remainders are retained. No profile is subtracted from any field or
trajectory, and the thirty-two-direction solve must pass the actual
independent checks rather than this attribution alone.

The subsequent ``coupled-potential-row-faraday-n016-20261117.json``
tests the **signed magnitude**, not a fitted time profile. In the
assembly's nondimensional variables, Green's identity gives

.. math::

   -\frac{\eta^T R_{\rm free}}{r^2}
   =\int_{S^2}\eta\left(\dot b_r+
       \operatorname{curl}_S\mathbf E\right)\,d\Omega,
   \qquad R=H\dot x+Wx+f.

Both free-potential rows have this sign: the lower free scalar varies
the lower potential jump positively, whereas the upper free scalar
varies the total upper potential negatively. The Green-identity unit
test includes the current/potential cross terms and the total upper
trace. The physical check evaluates the boundary loads directly and
pairs independently reconstructed normal magnetic rates with twelve
lower and six upper smooth test functions. These functions belong
exactly to the existing scalar trial; no field or residual is fitted.
They vanish at chart ends, so this check complements rather than
replaces interface-crossing patches and whole-boundary weak moments.

At magnetic degree/radial order 192/128, the largest relative
disagreement between predicted and physical moment vectors is
0.0114 percent below and 0.000112 percent above. Doubling boundary
quadrature from 12 to 24 changes a signed moment by at most
``1.56e-25 T/s``. Magnetic refinement to 256/192 reduces the largest
lower disagreement to 0.00367 percent, but increases the upper maximum
to 0.000291 percent. These are discrepancies relative to the measured
defect, not physical-field error percentages or bounds on other tests.
This directly identifies the unfulfilled temporal equation as the
dominant error in these boundary moments. It does not establish full
ribbon consistency or eliminate the remaining spatial uncertainty.
The report embeds its executed source, also preserved in
``coupled-boundary-row-interval-sources-20261117.tar.gz``.

The reusable ``scripts/tools/check_coupled_boundary_rows.py`` adds
joined test polynomials that remain nonzero across every chart join.
The completed ``coupled-joined-boundary-row-faraday-n016-20261117.json``
therefore also tests the distributional interface contributions.
Its largest lower signed-moment disagreement is 0.110 percent at
192/128 and 0.0700 percent at 256/192. The upper disagreement is
``7.05e-9`` relative at the baseline, increasing to ``1.87e-5`` with
the finer magnetic observer. That nonmonotone upper result is retained;
the fixed evolution mass has not been refined with that observer.
Doubling boundary quadrature changes a moment by at most
``5.09e-26 T/s``. These comparisons still do not establish full-ribbon
consistency or bound the missing magnetic tail.

The test polynomials use analytic Bernstein coefficients and exact
knot insertion, not a collocation fit. This removes roundoff exposed
by the fine clustered knots without changing a tolerance or a physical
field. The two families and both Fourier phases are checked at coarse
and actual fine resolutions. The 306-test
``coupled-joined-boundary-and-initial-rate-contracts-20261117.xml``
also checks the rigid-rotation curl against both direct and fast
harmonic integrations, including the actual IGRF coefficients.

``coupled-joined-moment-temporal-n023-20261117.json`` reuses the saved
operator products to track these same joined tests through direction
23. From 16 to 23 directions, the sampled maximum norm of their
predicted defect moments decreases by factors 4.06 below and 12.52
above. The maximum occurs initially on the 2,401 sampled times.
These are fixed test-moment norms, not whole-field RMS values or a
new independent field observation. The full ODE defect is nonmonotone:
at zero seconds it rises from 3.71 at direction 22 to 4.62 at 23.
Both facts are retained. The refined physical reconstruction must
still verify the prediction, including current and full-ribbon tests.

The twenty-direction checkpoint and
``coupled-equilibrated-temporal-n020-20261117.json`` are now saved.
The normalized full ODE defect at zero seconds decreases from 14.41
at sixteen directions to 4.07 at twenty; it remains unresolved and
intermediate directions are not monotone. Magnetic-rate changes in
the computed energy norm are 0.093--0.435 percent at the saved times.
The standard trajectory checker now also evaluates the same projected
exponential on a dense temporal grid, reusing the saved operator
products. A QR norm retains every residual direction, is checked
against explicit full residuals, and avoids a subtractive squared
Gram norm. The manufactured test detects a defect whose maximum is
hidden between saved times. This sampled interval audit runs
automatically on the thirty-two-direction result; it is neither an
independent Faraday check nor a continuous-time error bound.
All 291 focused observer, electric, induction, temporal and spectral
energy tests pass in
``coupled-boundary-row-and-interval-contracts-20261117.xml``.

The longitude control also batches the reference and evolving fields
on the same geometry. The main observer now uses this same operation
to avoid a second geometry traversal, with a distinct drive multiplier
for each observation column. No physical column or rate is changed.
All 100 focused observer/time tests pass in
``coupled-batched-boundary-contracts-20261117.xml``; the preceding
observer source remains archived for reproduction of its reports.

The ribbon observer now checks both transverse directions, not only
apex-varying ribbons. The comparison table and detailed component
controls below concern the preserved earlier states unless explicitly
identified as checks of the corrected trajectory.

The steady solve does not use a magnetic mass operator. Its independent
checks below therefore remain valid while the matching dynamic response
and independent checks are being completed. **No dynamically converged,
independently accepted full IGRF trajectory exists yet.** Detailed controls, including
unfavorable refinements, are retained in :ref:`igrf-validation-plan`.

Four distinct numerical limitations have been isolated:

* **Potential work:** accurate energy on one field hid inaccurate work
  on fine scalar tests. A surface-Laplacian resolvent now evaluates the
  same self-energy identity without that singular-kernel quadrature.
  Refining its auxiliary space changes the full coefficient-work vector
  by ``9.66e-6`` below and ``2.27e-6`` above. These are tests on the saved
  physical trace, not bounds for arbitrary rates. Returning that work
  through the physical source adjoints changes its full current vector
  by only ``1.23e-13`` below and ``1.03e-11`` above. Current/free-scalar
  pairings agree with the same total trace to ``3.1e-15``. Reflection,
  current-field energy and arbitrary evolving rates remain separate
  requirements.
* **Poloidal current reconstruction:** increasing angular degree at
  fixed radial sampling can alias the source and overestimate energy.
  Independent off-node current and continuity checks identify this
  mechanism. At 128 source radii and degree 192, the largest relative
  continuity/current-moment defects across eighteen probes are
  ``7.35e-6``/``8.43e-5``. Green/energy quadrature of that fixed source
  is already converged. The completed 256-radius/degree-384 control
  has independent DF-source errors below ``1.2e-6`` at four off-node
  radii, and energy-quadrature changes below ``1.9e-13`` in the stated
  mixed-current metric. Angular refinement from 96 to 192 and then
  192 to 384 changes that form by at most 7.25 and 1.83 percent.
  Boundary-potential liftings give the same conclusion. This is
  decreasing angular error, not a certified bound on its remaining
  tail or an error estimate for a dynamic trajectory.
* **Toroidal radial integration:** the completed 64-to-128-shell mixed
  energy change is -3.92 to +4.25 percent. An independent analytic
  dipole calculation predicts -3.87 to +4.21 percent for the same
  closed-current/logarithm mixture. This strongly identifies radial
  quadrature. The completed 96-to-128-shell cross-check changes the
  mixed form by at most 0.0420 percent, versus the independent analytic
  prediction of 0.0378 percent. These refinement differences are not
  bounds on the complete IGRF error or percentages of the original
  dynamic Faraday discrepancy.
* **Auxiliary shell coordinate:** the old cap scalar coordinate
  ``1-cos(a)`` develops a square-root layer for an otherwise smooth
  magnetic field as an observation sphere approaches the upper boundary.
  The shell Poisson trial now uses normalized reference-dipole colatitude;
  actual IGRF geometry and all physical sources remain unchanged.
  At the same sixteen intervals, an independent dipole volume/sheet
  whole-gap energy test improves from ``3.52e-6`` to ``1.29e-10``.
  On the IGRF sphere closest to the upper boundary, the area-integration
  error falls from ``2.01e-5`` to ``2.22e-14``. The remaining cap-current
  angular error is separate: increasing source quadrature changes the
  three-shell mixed-current control by less than ``1.7e-10`` in its fixed
  gap norm. An independent dipole Green calculation reproduces that
  remaining error. Mapping the cap scalar knots from the source's
  field-line angle resolves it without adding coefficients: the tested
  high-order cap/sheet mixed-energy error at 128 intervals decreases
  from 0.697 percent to ``8.94e-8``. In actual IGRF geometry, the middle
  shell's 192-to-256-interval change is ``8.01e-9``; the near-lower
  shell's remaining closed/logarithmic contribution is ``1.15e-6``.
  These use the declared whole-gap norm for shell-density differences,
  not a whole-gap error bound. The corrected 96/128-shell integrations
  have now completed independently: their largest mixed-form change
  is 0.04204 percent, concentrated in the closed/logarithmic mixture,
  versus 0.03782 percent in the analytic benchmark. The saved steady
  energy alone changes by only ``1.9e-15`` relatively; it would miss
  this operator-direction error. The largest independently integrated
  field/work discrepancy is ``1.15e-10`` in the declared scaled metric.
  The largest recomputed *Euclidean* Poisson residual is ``6.43e-7``
  at the sphere closest to the upper boundary, despite the recursive
  CG tolerance of ``1e-11``; that tolerance is not a field-error bound.

The implementation retains all physical current families and energy
cross terms; no boundary load, regularization or artificial layer has
been introduced by these changes. The implementation passes the
755-test focused numerical suite, including explicit NumPy/JAX operator
checks and the new shell/interface tests. Code and
component verification do not replace same-trajectory validation of
the complete boundary, current, ribbon and energy equations.

Prepared full-current Poisson actions now retain only needed numerical
arrays, reducing sampled per-shell storage from about 350 to 137 MB
at 192 scalar intervals. The final 256-interval action retains 181 MB.
Bounded evaluation of traced geometry removes large repeated Fourier
temporaries without changing the sampled outputs. Both saved boundary
source inverses and their energy adjoints have been rechecked after this
refactoring. Refinement now uses each chart's actual spline knots rather
than inferring them from interval counts; the existing boundary maps
remain bit-for-bit unchanged. These changes preserve the steady state;
they do not by themselves validate the complete dynamic energy operator.

The complete assembly is now explicit in ``coupled_energy.py``. It
combines the source-tied traces, two independent free potentials, full
scalar self energies and current/potential cross terms in one state.
The harmonic continuation uses a separately resolved integration grid,
not automatically the boundary-work grid. Its small dipole control
has positive energy on every retained direction and evolves from a
steady state through a 20-percent drive step. Independently integrated
boundary power agrees with its magnetic energy rate to ``5.15e-14``
relative. The mixed-energy checks use separate magnetic volume integrals
and a generalized-eigenvalue scalar reference. **This is a composition
and dynamic-contract test, not the missing full IGRF trajectory or
its independent Faraday/interface validation.**
On the unchanged IGRF state, degree-192 scalar moments also agree with
independently integrated gradient moments within ``8.3e-13`` in the
declared energy norm. Refining the integration from order 12/480
longitudes to order 20/768 changes them by at most ``1.01e-12``.
These checks rule out significant projection quadrature error on those
saved traces; they do not bound arbitrary dynamic rates or the harmonic
tail above degree 192.

The full-state dynamic driver is now prepared and has passed the
small physical assembly, boundary-power, persistence and temporal
refinement tests. Its corrected-seed IGRF run is continuing beyond the
saved sixteen-direction approximation, without an accepted trajectory.
It retains the fine steady scalar spaces and all
current families. Read-only disk backing changes neither precision nor
quadrature; the independent three-shell current-source control agrees
within ``9.1e-13`` and its adjoint within ``2.6e-15``. The complete
energy, same-trajectory Faraday/interface checks and balanced numerical
uncertainty remain the acceptance gates, as detailed in the plan.

.. list-table:: Spatial refinement before the tighter initialization solve, microvolts
   :header-rows: 1

   * - Quantity
     - Previous 56/48 state
     - Targeted 64/56 state
   * - Maximum of thirty physical ribbons
     - 3.13665
     - 0.712424
   * - RMS of thirty physical ribbons
     - 1.37184
     - 0.299284
   * - Whole-domain cap CF mismatch RMS
     - 1.19426
     - 0.310411
   * - Whole-domain closed CF mismatch RMS
     - 0.0616292
     - 0.0341055
   * - Maximum lower surface-loop voltage
     - 0.00904374
     - 0.0117451

All thirty fixed ribbons improve. The largest normalized ribbon defect
falls from ``8.65e-8`` to ``2.84e-8`` of its stated path-voltage scale.
The lower loops worsen slightly, so this is **not uniform convergence
of every observable**. The solve takes 838 seconds and 19 actions;
its independently recomputed work residual is ``1.00315e-10`` for a
predeclared ``1e-10`` solver target. The work residual is not a physical
acceptance criterion. Path quadrature changes ribbons by at most
``2.41e-12 V``. Matched finite-offset interface checks approach the
electric/current transmission conditions but are not exact trace proofs.

An independent retracing control changes some of the small residuals
appreciably. One closed ribbon changes from +0.0426 to -0.1794
microvolts; one cap ribbon changes from +0.6326 to +0.1877 microvolts.
The worst original cap ribbon remains approximately -0.7005 microvolts.
These hold physical source fields fixed and retrace the paths; they
are not a re-solve on a different geometry. Geometry therefore remains
a measured uncertainty, not a reason to discard unfavourable probes.

The residual attribution also needed a diagnostic correction.
Enrichment reorthogonalizes the grazing basis function, so a coefficient
index cutoff does not identify the actual smaller current space.
``current_voltage_spectrum.py`` now projects onto the physical nested
spaces. Its first-five-direction increment reconstructs the cap
ribbons to 0.02595/0.05496 microvolts RMS/maximum in the old state and
0.01852/0.02891 in the new one. This supersedes the earlier raw-index
partition, not the solved fields or full reconstructed voltages. It
supports finite current-space truncation as the dominant sampled
steady discrepancy; it is neither a fitted correction nor an energy
error bound. Independent prescribed-field tests check the projectors.

The same state's transported volume FACs and separating currents now
pass independent harmonic current-continuity controls at degrees 12
and 24. Source orders 80/112 agree near floating-point precision;
halving radial differentiation steps gives the expected fourth-order
trend until roundoff. These are resolved current moments, **not yet
the complete magnetic field, dynamic Faraday or magnetic-energy check**.
The stable current basis is used directly in both radial harmonic
source integration and toroidal current-energy integration, without
conversion to ill-conditioned legacy polynomial coordinates.

Matching magnetic observations are now complete at degree/radial-order
12/24, 12/48 and 24/48. Scalar-value and gradient traces agree within
``1.2e-14``; boundary-current moments within ``2e-10``. Independent
Ampere checks at three interior radii have relative defects below
``3.9e-7`` in the 24/48 observer. Direct current-interpolation controls
account for those small defects. Solenoidality is within ``4e-13``.
The gap-plus-ball energy computed by volume integration agrees with
Green's identity, retaining all current/potential cross terms.
**This is a finite-band identity, not full energy or dynamic acceptance.**
Radial refinement changes the degree-12 energy by ``1.9e-8`` relatively;
adding degrees 13--24 adds 1.68 percent of the resulting energy while
leaving shared field modes unchanged within ``1.7e-15``. The unresolved
harmonic tail must still be controlled. See
``matching-magnetic-comparison-20261116.json`` and its source snapshot.

The higher observers now localize that slow energy tail. Almost all
of the degree-24-to-48 increment is toroidal. Integrating the known
sheet--sheet toroidal Green form directly, including mutual half-sheet
terms, removes most of the tail without increasing the current or
potential trial. The comparison uses the identity

.. math::

   H_L^{\mathrm{sheet-completed}}
   = H_L+\|(I-\Pi_L)\mathbf b_{SS,T}\|^2
   = H_L-H_{SS,T}^{(\leq L)}+H_{SS,T}.

The volume--volume, volume--sheet, poloidal, potential and lower-ball
terms remain in :math:`H_L`; none is removed or fitted. The added field
is strictly above the harmonic cutoff and orthogonal to every retained
field. Retained-mode interpolation error is checked separately; it is
not changed by this completion. Missing volume tails, their sheet
cross terms, and other harmonic tails still need convergence checks.

.. list-table:: Same-state total-energy change under harmonic refinement
   :header-rows: 1

   * - Harmonic degrees
     - Pure harmonic energy
     - Sheet-completed energy
   * - 12 to 24
     - 1.67975 percent
     - 0.0807612 percent
   * - 24 to 48
     - 0.873294 percent
     - 0.0156634 percent
   * - 48 to 96
     - 0.446392 percent
     - 0.00384789 percent

The direct sheet integral takes under three seconds for this contracted
state. Independent radial 64/96 and longitude 288/384 controls change
it by less than ``7e-10`` relatively. The remaining energy increments
are not rigorous bounds on the unknown tail, and state energy does not
certify rate energy. ``matching-energy-tail-comparison-20261116.json``
preserves the component spectra, common-mode comparisons and all sheet
controls. Analytic circle/Fourier tests verify mixed directed sheet
pairings without relying on the solved state. The additional
``matching-sheet-energy-r96-v384-interpolation-20261116.json`` control
checks the sheet contribution using the actual 48/64-point radial
interpolation; its finite-band energies agree with direct integration
to roundoff. This prevents confusing radial interpolation with a
strictly above-cutoff field completion.

The coordinated degree-96 observer control refines source, boundary,
longitude, radial, Green and energy quadratures together. Total energy
changes by ``1.7e-9`` and the sampled magnetic field by ``2.0e-8``
relatively, well below the remaining harmonic increment. Maximum
independent Ampere error is ``2.5e-7``, although not every probe
improves monotonically. The full comparison is
``matching-energy-balanced-comparison-20261116.json``. Geometry and
the solved state remain fixed in this observer control.

An exact potential/zero-normal-current coordinate change is also
verified on this state. Fields and boundary loads agree within
``9e-17`` relatively and total energy is unchanged. The earlier cross
energy is absorbed into the potential carrying both **total** normal
traces, not discarded. Neither total boundary normal is clamped.
This can simplify the energy action, but is not permission to replace
the complete spline/current state by a low-rank harmonic observer or
to equilibrate the potentials during dynamics. See
``matching-normal-coordinate-check-20261116.json``.

The retained magnetic energy now also has a verified reusable action:
degree-96/radial-64 blocks occupy about 13 MB and apply to two fields
in 0.04 seconds. Complete energy and mixed current/potential work agree
with the saved volume integral within ``2.7e-15`` relatively. The
full toroidal sheet-tail form covers all 226 sheet coordinates; its
last quadrature refinement changes the operator by ``2.0e-7`` relatively
without clipping or symmetrization. These are preparation results,
not a new trajectory. The reports are
``matching-magnetic-energy-action-portable-20261116.json`` and
``matching-sheet-tail-action-balanced-comparison-20261116.json``.

A finite harmonic observer cannot cover the entire joined spline
scalar trial: 9,408 scalar harmonics at degree 96 are fewer than
127,352 lower and 57,276 upper independent scalar coordinates. The
new :ref:`igrf-validation-plan` records exact Coulomb surface-work
identities for their complete potential self energy, independently
tested with singularity-matched physical quadrature. Their efficient
full-state action, the matched source/scalar adjoints and remaining
volume tails are still required before the dynamic solve. This is
not evidence of a new physical inconsistency or a defect in the
saved steady state, which never used a finite-band dynamic mass.

The full signed comparison, provenance, corrected attributions and
same-state current controls are recorded in
``targeted-current-refinement-comparison-20261116.json`` under
``docs/validation/igrf_interface_transmission_2026-10-24``. The
:ref:`igrf-validation-plan` keeps the remaining magnetic, dynamic and
visual acceptance gates explicit. Historical states and observations
remain in the cause investigation; they are not the current trajectory.

The finite steady solve imposes surface-Faraday and current-work
equations weakly; it does not set three pointwise curl components to
zero. Independent loops and ribbons test whether full steady Faraday
compatibility is approached outside that finite test space. New
finite-distance interface observations approach the required electric
and current jumps without revealing a persistent tangential-electric
jump; they are not exact limiting traces. Magnetic volume reconstruction,
dynamics and full energy on a matching trajectory remain separate
acceptance gates.
The current states, exact source snapshots and controlled comparisons
are recorded in
``docs/validation/igrf_interface_transmission_2026-10-24/cause_investigation_2026-11-13.rst``.

Earlier potential-refinement controls (15 November)
---------------------------------------------------

``joined-boundary-refined-solve-20261115`` used independently tested
lower and upper potential refinements, retaining all FAC/sheet modes,
geometry and boundary laws. Its saved lower work block was only a
preconditioner, never a substitute for physical work or Faraday checks.
The comparisons below describe that earlier development stage.

The latest corrected-geometry solve, ``joined-refined-solve-20261114``,
and its independent validation have completed. Its fresh work residual
is ``5.50273e-10``, above the requested ``1e-12``. The largest sampled
cap ribbon is 0.404644 mV, closed ribbon 0.103799 mV, lower circulation
0.308754 mV and upper circulation 0.316517 mV. Excellent current and
boundary-power checks do not establish full Faraday consistency.

New fixed-current controls identify the upper error as predominantly
meridional potential approximation: keeping currents, geometry and
boundary laws fixed, 24/48/96 potential intervals reduce the largest
upper circulation from 316.5 to 17.5 to 0.224 microvolts. Increasing
work quadrature leaves the coarse error unchanged. Independent path
quadrature and direct current reconstruction agree far more closely;
the electric interface jump converges too. These are not coupled
trajectories. On the lower boundary, the actual degree-seven source
inverse differs from direct Green edge voltages by at most 0.183
microvolts on the sampled paths, much less than the circulation defect.
An independent same-space lower-potential solve now reduces its scaled
work norm from ``9.60e-14`` to ``1.29e-21``, while its largest circulation
changes from 308.754 to 326.522 microvolts. Its fresh work agrees with
the coupled audit: tightening that existing block is not sufficient.
Nested cap-potential refinement now reduces the worst cap circulation
from 326.522 to 29.539 microvolts, with the currents and laws unchanged.
A coarser restriction gives 1164.477 microvolts. All four cap loops
improve under refinement; individual closed/crossing loops need not.
A Fourier decomposition finds the large cap defect mainly in retained
longitude modes, not an unresolved high-order tail. The completed
outer-work order-16/24 control has much smaller effects: its linear
sensitivity corresponds to at most 0.00129 microvolts in the sampled
circulations. This is not a rigorous error bound or a new coupled solve.
Combining the finest conditional boundary fields reduces the maximum
cap ribbon to 60.206 microvolts, but leaves current equations to be
re-equilibrated. These controls identify approximation error, not a new
physical term or permission to replace the observed electric field.
Pointwise inverse errors within metres of a separating footprint remain
more sensitive than integrated voltages, especially for small responses.
Full magnetic-energy and dynamic validation remain incomplete.

The detailed current evidence and reproducible controls are in
``docs/validation/igrf_interface_transmission_2026-10-24/cause_investigation_2026-11-13.rst``.
The following paragraphs retain the preceding development history.

The preceding same-space corrected solve and independent observations
have finished. The fresh work residual is ``4.04902e-10``. Independent
maximum cap-ribbon, lower-loop and upper-loop errors change from
0.568037/0.604323/0.985730 mV to 0.729416/0.320744/0.532503 mV.
The smaller boundary circulations do **not** establish uniform ribbon
convergence. These reports are ``corrected-source-solve-20261114`` and
``corrected-source-validation-20261114``.

The later run, ``joined-refined-solve-20261114``, adopts two independently
motivated changes. One continuous spline/Fourier scalar space replaces
the nearly overlapping upper SH/regional functions. Geometry orders
32/24/80 replace 24/16/56; current balance, tied liftings, source inverses
and all boundary evaluations are rebuilt consistently. Neither boundary
law, FAC family nor independent separating-sheet amplitude is removed.
The upper potential remains part of the magnetic state. Its block is
eliminated algebraically only for the steady solve.

The completed preparation and upper-only control are
``joined-refined-geometry-20261114`` and
``joined-refined-upper-check-20261114``. Physical upper-work superposition
and fresh evaluation agree near floating-point precision (``8.23e-16``
and ``2.57e-15``); the physical power identity agrees to ``1.38e-15``.
Upper equilibrium at fixed currents is ``2.86e-13`` relative to its
separate forcing contributions. These are conditioning and assembly
checks, not a validated coupled solution.

Independent boundary, current and ribbon checks completed after the
coupled solve, with all observation quadrature split at the actual
potential knots. The geometry and potential-space changes invalidate
reuse of old work/energy matrices. There is no completed matching
dynamic or full magnetic-energy validation. Current commands, scope,
source snapshots and reproducibility details are in
:ref:`igrf-validation-implementation`.

A separate fixed-state audit found aliasing in the lower potential's
SH projection: native spline panels alone did not resolve high-degree
harmonic test functions near the poles. Retaining the same field and
degree 72, targeted integration subdivision reduces disagreement
between scalar and gradient projections from ``1.89e-3`` to
``1.10e-10`` at unchanged Gauss order and longitude count. This changes
quadrature, not the field space, boundary law or coupled steady work.
The independent finer rule reduces the disagreement to ``2.96e-13``;
the two rules' free-potential energy Grams agree to ``3.51e-14`` relative.
The remaining lower tangential SH tail is 0.245%; the upper tail is
0.00636%. These are errors for the prepared free potentials, not
bounds over all currents or magnetic rates. The post-solve observer
now repeats the trace checks on the prepared and corrected states
together. Full matching current energy and dynamics remain unvalidated.

Earlier completed space comparison
-----------------------------------

The preceding completed steady candidate is
``cap-meridional-k4-solve-20261113-joint.npz``. Its coupled solve and
80 independent checks of the parent and new state are complete. The
fresh work residual is ``5.67363e-12``; the requested ``1e-13`` target
was not met in twenty corrections. Adding four cap potential knots
removes the specifically identified omitted test, but does **not**
remove the ribbon discrepancy.

.. list-table:: Earlier comparison on unchanged physical paths (mV)
   :header-rows: 1

   * - Space
     - Ribbon
     - Lower circulation
     - Upper circulation
   * - Previous joint state
     - 0.670
     - 0.262
     - 0.178
   * - Added meridional cap potentials
     - 0.911
     - 0.132
     - 0.175

The larger ribbon is partly a loss of cancellation, not equivalent
growth of every underlying defect. The endpoint attribution below
separates this explicitly. **Uniform convergence remains unproven.**
Current continuity on these paths is ``2.13e-10`` relative, including
separating sheets. Boundary power balances to ``2.08e-15`` relative;
this is not a full magnetic-energy or dynamic check. No matching
dynamic trajectory has been solved.

The subsequent endpoint separation localizes 98.1% of the worst
curl-free ribbon mismatch to chart-longitude orders 25--32, just beyond
the cap-current cutoff at 24. The corresponding physical current tests
also detect unresolved content beyond degree 20 and order 24. This
is evidence of a current/potential test-space imbalance for the
computed field, not proof that another coupled solve will remove every
error. Source-integration error can also generate content outside the
retained spaces; the controls below now establish such an error.

These earlier completed-state reports are ``cap-meridional-k4-solve-20261113-validation``,
``cap-meridional-endpoint-attribution-20261113`` and
``cap-meridional-mapping-attribution-20261113``. They retain signed
errors and exact saved-state provenance. No state is corrected by
subtracting a diagnostic electric-field component.

Cause-isolation controls, 14 November
-----------------------------------------

The current-expansion run was observed at a frozen intermediate
iterate. Direct fields confirm that its original worst ribbon improves
from -0.911 to +0.392 mV, but upper circulation grows from -0.175 to
+0.967 mV. The correction transfers error from curl-free endpoint
mapping into boundary curl; this is not uniform convergence. More
accurately solving the existing upper-potential block changes voltages
by only 0.000284 mV. Independent omitted potential tests detect much
larger errors than retained tests.

Fixed-current harmonic and longitude refinements do not monotonically
improve this discrepancy. A separate meridional cap-gradient test is
more sensitive, reaching 2.47 mV in its gradient-normalized functional
(not an actual ribbon voltage). It exposes a radial span absent from
the current upper representation. Thus degree/order numbers alone are
not evidence that the current and potential spaces are balanced.
Simply adding those radial tests also does not produce a successful
fixed-current correction. However, the same solver recovers an
independently manufactured physical boundary field to ``2.1e-11``
relative once it is included in the space. Bounded-current divergence
and curl identities pass at roughly ``1e-8`` through harmonic degree
48. These controls identify unresolved computed-field directions and
rule out several simpler numerical explanations; they do not establish an
accepted replacement discretization, complete interface compatibility
or full model validity.

A subsequent control identifies why the aggressive radial enrichment
was misleading: its stored-factor correction and physically synthesized
correction differ by up to 1.95%. The stored version is stationary,
but the physical version increases the very objective it should
minimize. Nearly overlapping potential columns and large cancelling
coordinate coefficients generate spurious work against the dominant
conservative electric field. Rectangular factors alone do not prevent
this. The refinement diagnostic now reports physical stationarity
and reconstruction agreement, not only coordinate residuals.

This numerical defect is strongly amplified in the failed extension;
the original frozen state's discrepancy is only ``5.18e-14`` relative
in the factor norm. It therefore explains a failed refinement, not
the entire original ribbon error. The completed coupled solve used
the unchanged old operator. A separate check includes the singular currents,
separating sheets and transmission lifting: their tested divergence
and curl identities agree within ``4.05e-8`` relative through degree
48. Full electric-interface and dynamic acceptance remain open.

An identity-controlled counter-test supports the diagnosed numerical
mechanism. Free-potential tests do exactly zero work on a conservative
electric gradient. Evaluating that identity before the ill-conditioned
projection prevents the spurious forcing: radial refinements now give
curl moments 0.371, 0.201 and 0.125 mV instead of growing to 23 mV.
The total physical electric field is retained; only this mathematically
zero contribution to the free-potential equations is excluded.
Hodge refinement changes path corrections by at most 0.00225 mV.
The corresponding harmonic refinement also improves its curl tests.
These fixed-current controls do not solve the coupled mapping equations;
they identify a remedy to test in the complete work operator, not an
accepted replacement trajectory.

The complete upper source-work identity now includes all current,
potential and sheet-transmission terms. Its large-field power checks
agree closely with the sampled operator, but a stricter reciprocal
cross-term check exposes a 0.28% work discrepancy in the small coupled
correction. The new action is therefore **not yet an accepted
replacement**. Current divergence/curl checks on that correction are
also less accurate than checks on the much larger total fields.
Tests are separating source integration, cancellation, interpolation
and native boundary sampling before another coupled solve is adopted.

One definite integration defect is now localized: upper cap currents
still use a flat source-chart rule, although physical longitude
distances collapse toward the pole. A panelled, metric-scaled rule
recovers an independent degree-one analytic current field on the
actual IGRF charts to roughly ``6e-15`` relative at the tested points;
the old order-32 rule errs by up to ``7.4e-5`` there. It changes
quadrature, not physics or state resolution. This correction is now
in the shared evaluator, but was not in the completed solve. It does not
by itself settle the missing approximation-space directions above.
On twelve difficult native chart pairs of the actual saved correction,
the old source integration differs by 0.752% of the two-meridian net
correction norm. Changing the graded rule from order 32 to 48 gives
only ``2.69e-8`` in that same normalization. This verifies the numerical
primitive on those fields; global work and a corrected coupled
trajectory still require validation.

An independent global inverse now confirms the attribution. Reconstructing
the current from its prescribed surface divergence and curl predicts
the same 0.28% work discrepancy. Replacing only the evaluated current,
with physical coefficients and boundary laws unchanged, reduces the
work-identity mismatch from 0.287% to 0.000631%; the reciprocal
cross-term error falls about 47-fold. On the difficult native points,
the graded Green repair agrees closely with this independent inverse.
The residual work mismatch is within the demonstrated numerical
reconstruction uncertainty, not an assertion of exact equality.
Reports: ``cap-current-interim-step2-upper-poisson-balanced-20261114``
and ``cap-current-interim-step2-upper-reconstructed-work-20261114``.
These are fixed-state repairs; the coupled trajectory is not yet repaired.

The current repair is not the whole Faraday remedy. Re-solving the
existing 2244 upper-potential equations with that repaired current
changes the worst upper circulation only from 0.967 to 0.964 mV.
A separate weighted scalar Poisson solve enforces the same steady
upper boundary equation in one joined-chart potential space, with
currents and lower fields fixed. Its two path circulations decrease
from +63.7/-68.2 microvolts at 64 intervals/order 64 to +2.88/-2.91
microvolts at 192 intervals/order 88. The electric interface jump
also decreases. Independent knot-split path integration agrees within
nanovolts, excluding path quadrature as the cause of those residuals.
Crossed controls give the same improvement when only meridional
potential support is increased; increasing Fourier support alone
does not. At fixed space, finer work quadrature changes the two
circulations by less than 3e-11 V. Thus the reference's remaining
microvolt curl is a meridional approximation error, not unresolved
path or work integration on these probes.

This identifies a remaining upper potential-space limitation after
the integral repair. It is a boundary-only reference, not a coupled
solution or a practical production representation: the finest scalar
space has 68,853 coefficients. The unchanged lower circulations are
still 0.316 and 0.581 mV, and the full ribbon mismatch is not removed.
Reports: ``cap-current-interim-step2-upper-repaired-block-20261114``
and ``cap-current-interim-step2-upper-chart-closure-reference-20261114``.

The lower boundary has another independent approximation scale. Its
current-to-field Poisson inverse at the native work rule differs from
direct Green fields by up to 94 microvolts on these same paths.
Increasing meridional intervals 192 to 288 to 384 reduces that maximum
to 29 and 12 microvolts, with Fourier order fixed at 64. Quadrature
changes at fixed inverse space barely change the circulations. The
stored electric Hodge fields can agree much better than the underlying
current inverse does; their projection error largely cancels the
inverse error on these paths. Checking only reconstructed electric
fields therefore does not bound both errors separately. The analytic
constant-alpha dipole test independently verifies convergence of the
inverse to the known physical current. Report:
``cap-current-interim-step2-lower-inverse-fine-20261114``.
Direct Green order 32 to 48 changes both critical-arc voltages by
less than 1.3e-10 V, including the seed and small correction. Thus
the measured microvolt discrepancy is not explained by the direct
reference's source quadrature. This control is saved as
``cap-current-interim-step2-lower-direct-q48-20261114``.

The shared surface inverse now supports an explicit spline degree
without changing the physical FAC/potential state. At degree seven,
192 intervals reduce the two critical-arc inverse errors from
48/94 to 0.19/0.33 microvolts; 256 intervals give 0.034/0.022 microvolts.
Intermediate errors are not monotonic, and finer work quadrature
changes the 192-interval errors by about 0.03 microvolts. These are
verified source-inversion improvements, not full-model acceptance.
The same degree is used by field evaluation, current energy and the
work adjoint. Independent tests check their reciprocity and interface
traces; coefficient readers reject a mismatched spline space.

The old coupled run has completed. Its final direct maxima are
0.568 mV for cap ribbons, 0.604 mV for lower circulation and 0.986 mV
for upper circulation. Its tiny recorded power balance uses the old
operator and does not validate the repaired calculation. Its sources
and results remain preserved as a baseline.

The next coupled comparison must hold the physical state space fixed
while correcting the upper integral and controlling lower source-inverse
accuracy, then inspect the same ribbons and boundary circulations.
Retain complete work duality and reciprocity
checks on total fields **and the small correction**. Only after the
operator accuracy is controlled can further degree refinement
distinguish approximation error from an inaccurate operator.
The observed omitted modes alone do not establish how much additional
physical resolution is necessary.

The detailed evidence, negative controls, reporting-bug recovery and
remaining decisions are in the :download:`cause investigation
<../validation/igrf_interface_transmission_2026-10-24/cause_investigation_2026-11-13.rst>`.

Targeted coupled correction in progress
---------------------------------------

``cap-current-p24-m32-log32-20261113`` continues that exact candidate.
Bounded cap currents increase from degree/order 20/24 to 24/32; cap
residues, separating sheets and the closed logarithmic FAC trace all
reach order 32. Extending the logarithmic trace as well avoids leaving
an order-24 cutoff on the opposite side of the same footprint. Its
current and tied transmission field use the same added amplitudes.
No new interface law, smoothing, magnetic scale or physical state
family is introduced.

The trial adds 1,240 current coordinates (1,160 bounded cap, 64 residue
and sheet, 16 closed logarithmic), increasing the total from 18,584
to 19,824. Lower and upper potential spaces already reach longitude
orders 40 and 36 and are retained exactly, including the newly added
cap knots. **Every potential and current amplitude remains free in
the solve**; unchanged basis size does not mean frozen coefficients.
Closed smooth-current degree/order remains 24/36. This is a targeted
coupled representation test, not a simultaneous refinement of every
geometric, meridional and quadrature scale.

The actual prepared coefficients contain the detected ``p=21,m=0``
test and both ``p=20,m=25`` Fourier tests exactly, including their
mean-current subtraction. Saved amplitudes and retained source columns
are bitwise unchanged; contracting the differently sized arrays changes
the source values by only ``1.17e-17`` relative from summation order.
The first two completed upper blocks retain every old column and the
drive bit-for-bit. The updated focused suite passes 121 tests, including
exact embeddings, logarithmic-tail preservation, both Hall work
directions, checkpoint integrity and automatic failure propagation.

The preparation now reads rectangular factors from the actual latest
parent directory, not a legacy intermediate factor report. Retained
columns and forcing are copied bit-for-bit; only added upper-load
columns are integrated. Pure lower enrichment can still hard-link
unchanged factors. The old nested preconditioner is reused with both
Hall cross terms. Lower rule 64/48/128/6 only prepares its border;
the solve retains the physical lower rule 192/64/256/8 and upper rule
96/128/32. The requested residual tolerance remains ``1e-13``.

``cap-current-p24-m32-log32-20261113-run.sh`` runs both preparations,
then the joint solve, independent boundary/current/ribbon observations,
and the two-boundary Hodge/current-test attribution on the **new**
states. It stops before solving if either preparation fails. It does
not run full magnetic energy or dynamics, or declare physical
acceptance when a process finishes. Initial timing-only blocks in
``cap-current-p24-m32-20261113`` predate the logarithmic extension and
are not inputs to this solve. Numerical sources and the recipe are
preserved in ``cap-current-p24-m32-log32-sources-20261113.tar.gz``.

Preparation is complete and the coupled correction is in progress;
there is no accepted corrected ribbon result yet.
The decision is whether the dominant old order-25--32 CF defect falls
without worsening boundary circulation, current continuity or other
fixed physical paths. Only then can matching full-energy and dynamic
validation proceed. Earlier trajectories cannot validate this state.

Preceding crossed comparison
----------------------------

``balanced-cap-p20-m24-crossed-20261112-joint.npz`` is the parent of
the latest candidate. All three crossed solves and their 160
independent checks are complete. Its fresh joint
work residual is ``6.97740e-12``; the requested ``1e-13`` target was not
met within ten corrections. Current-only and potential-only residuals
on their retained equations are ``7.96518e-12`` and ``2.06378e-13``.
Neither a completed process nor a small residual means acceptance.

On the identical physical paths, maximum absolute errors are:

.. list-table:: Crossed steady comparison (mV)
   :header-rows: 1

   * - Space
     - Ribbon
     - Lower circulation
     - Upper circulation
   * - Parent
     - 1.763
     - 0.0760
     - 0.0993
   * - Current refinement
     - 0.710
     - 0.2582
     - 0.2247
   * - Potential refinement
     - 1.785
     - 0.0764
     - 0.0930
   * - Joint refinement
     - 0.670
     - 0.2616
     - 0.1784

Current refinement produces most of the ribbon improvement, but other
checks worsen: **uniform convergence has not been demonstrated**.
The current-continuity defect remains ``1.62e-9`` relative, including
separating sheets. Joint lower/upper dissipation is 51.6324/426.0220 MW,
balanced by 477.6544 MW of driving power to ``1.28e-15`` relative.
This integrated boundary-power check is **not** full magnetic-energy
or dynamic validation. No matching dynamic trajectory has been solved.

The complete report is
``balanced-cap-p20-m24-crossed-20261112-validation.json``. Its parent is
``joint-factored-upper-solve-20261112``; older histories cannot validate
the replacement.

What was actually refined
--------------------------

The completed comparison retains that parent space exactly and crosses
current-only, potential-only and joint extensions. The prepared trial
``balanced-cap-p20-m24-potentials-m40-m36-20261112`` has 17,936
coordinates: 680 added current coordinates, 1,152 added lower potentials
and 96 added upper potentials. Bounded cap degree/order becomes 20/24,
residue/sheet order 24, lower-potential order 40 and upper regional order
36. Closed-current degree/order 24/36, upper SH36/radial10 and the
geometry remain fixed. This is a targeted cap/interface comparison,
**not** a claim to have refined every approximation.

The lower border uses rule 64/48/128/6 only
for preconditioning. Final physical actions retain rule 192/64/256/8.
Upper work retains its 96/128/32 sample rule and the existing passive
factor columns exactly; only new columns are evaluated. A shared
bordered LU retains both Hall directions and avoids refactorizing the
whole parent for each case. Neither this LU nor its Schur complement
is used as an energy metric or as the acceptance residual.

The solver and observer have independent manufactured linear-system
tests. The completed comparison uses the same physical boundary paths,
direct Green fields, separating-sheet fluxes and final-audit powers for
each saved solution. The improved but nonzero ribbon discrepancy remains
unresolved; the tests do not substitute for physical convergence.
All 1,832 new lower-work columns pass the forward/transpose consistency
check, including after diagonal normalization (relative defect
``1.81e-15``). Their Hall asymmetry is retained. The current focused
regression run passes 131 tests plus ten new diagnostic tests, with
nine further JAX factor checks;
the strict documentation build also passes. These are numerical
implementation checks, not physical acceptance.

Localization of the remaining lower-boundary error
---------------------------------------------------

The potential extension above changes longitude order, **not the cap's
16-interval meridional mesh**. Thus the word "joint" does not imply
that all coupled spatial scales were refined together.

``balanced-cap-radial-split-tests-20261113`` tests the same electric field
with compact, axisymmetric scalar functions on 16- and 32-interval cap
meshes. For an exact steady field,
``integral (n cross grad chi).E dS`` vanishes. The existing tests have
normalized residuals at most ``5.48e-12``; finer tests detect
``3.06e-7``. Their zero-work gradient control is below ``2.5e-18``.
Integration splits every native and diagnostic spline knot. Quadrature
orders 6 and 8 agree in the largest finer-test residual to roundoff.
Before that explicit knot split, their relative difference was only
``3.2e-8``. These figures use test L2 norm times the root-sum-square
of the CF and DF field norms, not the small DF field norm alone.

``balanced-cap-radial-load-split-tests-20261113`` repeats the test on
the physical lower load, **before electric Hodge projection**. It uses
the saved source inverse and unchanged native potential. Retained and
finer tests give respectively ``6.50e-13`` and ``2.824e-7``, normalized
by test L2 norm times the actual electric-field L2 norm. The independent
CF control is below ``2e-18``. The preceding order-6/order-8 load checks
agree to ``3.5e-8`` relative, and the knot-split result agrees with the
latter to ``3e-9``. Thus this signal is not merely an artifact of the
electric Hodge decomposition. These two differently normalized reports
must not be subtracted as an error estimate.

This identifies unresolved meridional content in lower Faraday closure,
not a need for more longitude modes. It does not yet prove that cap
potential refinement removes the entire mapped-ribbon discrepancy.
Any correction must re-solve currents, both potentials and interface
conditions together; holding the current fixed is only a diagnostic.
The independent tests neither add a constitutive law nor replace the
electric field with a fitted gradient. They do not establish uniform
accuracy or exclude additional errors at the upper boundary.

Fixed-state integration and reconstruction controls
----------------------------------------------------

``balanced-boundary-error-budget-20261113-corrected.json`` observes
the joint state and two late-iterate differences on the same cap paths
at apex longitude 4.6. Difference columns have zero prescribed drive.
The completed controls distinguish measured sensitivities:

.. list-table:: Maximum changes on these paths (mV)
   :header-rows: 1

   * - Control
     - Lower circulation
     - Upper circulation
     - Ribbon voltage
   * - Perimeter order 12 to 24, source order 32
     - ``5.2e-11``
     - ``6.3e-10``
     - ``5.5e-10``
   * - Source order 32 to 48, perimeter order 24
     - ``4.8e-9``
     - ``2.9e-7``
     - ``3.7e-7``
   * - Late iterates 8/9 to the final state
     - 0.00168
     - 0.0128
     - 0.0118

The source-order change is less than 0.4 nanovolts on the ribbons,
against their remaining 0.670 mV error. These integration rules are
not the limiting approximation on the checked cap paths. Late-iterate
changes are not rigorous bounds on every unresolved solver direction.

The companion ``balanced-source-inverse-budget-20261113-corrected``
and ``balanced-source-inverse-fine-budget-20261113-corrected`` compare
the source inverse with the direct Green load on unchanged paths.
Refining rule 192/64/256/8 to 256/80/320/8 reduces the maximum edge
disagreement from 0.02073 to 0.001314 mV. The electric Hodge
reconstruction differs from direct integration by at most 0.001901 mV
per edge on the worst lower patch. Its curl-free loop is negligible;
the divergence-free electric component carries the circulation.
These sensitivities can cancel and must not be added into a certified
uncertainty bound. They do not measure a coupled re-solve's response.

The new diagnostic initially partitioned crossing patches by chart
angle, which jumps at the separator. The corrected reduction uses
continuous apex radius. Its crossing loops now match the original
independent observer; all non-crossing records are unchanged. Only the
new diagnostic's crossing summaries were wrong, not the original
validation, saved fields or cap results. The three ``-corrected``
reports supersede the initial reductions. Both originals and their
producer snapshot remain archived; no physical calculation was rerun
to repair those summaries.

Targeted meridional re-solve
----------------------------

``cap-meridional-k4-20261113`` retains the 17,936-coordinate joint
state and adds 648 independent cap potentials: four spline-knot
insertions on both legs, each with all 81 real Fourier columns through
order 40. The knots ``1/32, 3/32, 5/32, 7/32`` split the first four
native cap elements in ``sin(angle)``. They cover the failing resolved
patches without changing any current, logarithmic residue, common
interface value/slope, or upper load law. This is a local meridional
extension, not a global convergence claim.

The prepared field agrees with its parent to ``8.0e-17`` relative.
The strongest previously omitted compact test lies in the enlarged
scalar space, verified by exact spline-coefficient embedding. Its work
should therefore be controlled by the coupled solve, rather than remain
an untested mode. Independent patches and other omitted tests still
need to improve; satisfying this one retained test is not acceptance.

Upper sample factors are reused exactly with a relabelled index map.
The parent LU and Schur complement are composed as block solves, not
rebuilt into a rounded dense operator. Both nonsymmetric Hall blocks
are retained. The lower border uses rule 64/48/128/6 only as a
preconditioner; complete physical work retains 192/64/256/8, splitting
the new knots. Every current and both boundary-potential amplitudes
remain free in the re-solve.

The coupled solve and its independent observer are complete. The
previously strongest omitted compact test falls from about ``3e-7``
to ``1e-11`` normalized work. The largest remaining fine tests move
to other meridional locations: ``1.77e-7`` and ``9.20e-8`` on the two
legs. They are still omitted tests, not solved equations. Satisfying
the added directions therefore does not establish full convergence.
This workflow does not launch dynamic or full magnetic-energy validation.

Endpoint attribution of the worsened ribbon
-------------------------------------------

``cap-meridional-endpoint-attribution-20261113.json`` reuses the saved
endpoint fields and the exact seed/final work audits. At the worst
cap edge (apex longitude 4.6, leg 1, lower apex-radius edge), the lower
voltage changes by 0.242104 mV; the upper changes by only 0.000900 mV.
The measured lower Hodge components give the algebraic decomposition

.. math::

   V_U-V_L=(V_U-V_{L,\mathrm{CF}})-V_{L,\mathrm{DF}}
            +(V_{L,\mathrm{CF}}+V_{L,\mathrm{DF}}-V_L).

.. list-table:: Signed contributions on this one ribbon (mV)
   :header-rows: 1

   * - Contribution
     - Previous joint state
     - New state
   * - Upper total minus lower CF
     - -0.784719
     - -0.783326
   * - Minus lower DF
     - +0.116741
     - -0.129150
   * - Lower reconstruction remainder
     - -0.001900
     - +0.001394
   * - Physical ribbon total
     - -0.669878
     - -0.911082

The upper-minus-lower-CF term hardly changes. The lower rotational
contribution reverses sign, removing a cancellation that previously
made the total ribbon look better. This distinguishes local Faraday
closure from endpoint mapping; neither is accepted by improving the
other. The upper field in the first term remains the **full physical
load**, not its CF projection. Upper circulation is still nonzero, so
that term cannot yet be called a pure CF-to-CF mapping error.

The report also separates the lower current contributions. On this
edge the free-potential response changes the voltage by +18.396233 mV,
while the remaining current/tied-lifting response contributes
-18.154129 mV. Their near-cancellation leaves +0.242104 mV. These are
coupled physical responses, not evidence of a roundoff defect. The
lower Hodge reconstruction differs from direct fields by at most
0.001394 mV per edge on the four observed cap patches. This checks
electric reconstruction only, not the source inverse or every omitted
solver direction on the new state.

The following two-boundary separation completes that diagnostic.
Another cap-potential-only extension is not justified by this result
alone. No new model law, fitted electric correction or dynamic
validation is implied by this attribution.

Two-boundary separation and unresolved current tests
-----------------------------------------------------

For a steady solution, Faraday requires ``curl E=0`` in the gap;
ideality then makes the scalar electric potential constant along each
connected field-line segment. Thus the two oriented endpoint integrals
of a tube ribbon must agree. This does not use displacement current,
and is not an extra equation imposed on top of dynamic induction.
For a nonsteady solution the changing ribbon flux must instead be
retained. All observations in this section concern the saved steady
states, not that dynamic identity.

``upper_hodge_check.py`` recovers the sampled physical upper load
directly from its immutable rectangular work factors. It applies
``sqrt(Z/W)`` to ``F x+d``, without inverting the grazing impedance or
recomputing Green integrals. ``upper_chart_hodge.py`` then reuses the
lower observer's scalar Poisson calculation on two joined upper caps.
The common scalar trace lies on the actual grazing curve; it does not
impose endpoint conjugacy. Independent analytic gradients and rotated
gradients check its orientation and CF/DF separation.

Write ``epsilon=V_CF+V_DF-V_direct`` separately at each boundary. The
exact bookkeeping identity is

.. math::

   V_U-V_L=(V_{U,\mathrm{CF}}-V_{L,\mathrm{CF}})
       +V_{U,\mathrm{DF}}-V_{L,\mathrm{DF}}
       +\epsilon_L-\epsilon_U.

.. list-table:: Worst final ribbon, same path and state (mV)
   :header-rows: 1

   * - Contribution
     - Signed voltage
   * - CF-to-CF endpoint mismatch
     - -0.754233
   * - Upper rotational field
     - -0.029880
   * - Minus lower rotational field
     - -0.129150
   * - Lower reconstruction remainder
     - +0.001394
   * - Minus upper reconstruction remainder
     - +0.000787
   * - Original physical ribbon
     - -0.911082

Filtering only the two scalar Hodge coefficients, and evaluating their
gradients with the unchanged physical metrics, partitions that CF
contribution as follows:

.. list-table:: Chart-longitude spectrum of the CF mismatch (mV)
   :header-rows: 1

   * - Fourier orders
     - Signed voltage
   * - 0--24 (retained cap-current order)
     - -0.007489
   * - 25--32
     - -0.739738
   * - 33--64 (remaining observer orders)
     - -0.007006

These are orders in **field-line chart longitude**, not geographic
longitude or spherical-harmonic degree. Their sum reproduces the CF
line integral; this is an attribution, not a filtered replacement
solution. A 96-to-128 interval observer refinement changes the total
CF contribution by 0.0000296 mV and the order-25--32 contribution by
less than 0.00000003 mV. Local interpolation orders 8 and 12 change
the latter by less than 0.00000002 mV. The sampled upper work rule,
geometry and actual magnetic state are held fixed in these controls.

The complementary test pairs the CF scalar mismatch with admissible
bounded cap currents. With ``mu=sin(angle)``, their profiles are
``[P_p(2*mu-1)-(-1)^p]/mu`` times the existing polar envelope and
Fourier factor. Constant-alpha subtraction removes net flux on each
leg, so a scalar gauge cannot create a residual. These tests introduce
neither a grazing residue nor a new sheet. The reported equivalent
voltage divides work by the source-flux L2 norm in ``(mu,longitude)``
and by ``sqrt(2*pi)``. It is **not** the solver's dissipation norm,
the complete steady-work residual, or the voltage on a particular
ribbon; the two tables' magnitudes must not be equated.

.. list-table:: Maximum CF current-test voltage, final state (mV)
   :header-rows: 1

   * - Tested subspace
     - Maximum
     - Strongest degree/order
   * - Retained degrees 4--20, orders 0--24
     - 0.000646
     - 19/0
   * - Added degrees 21--48, orders 0--24
     - 0.028673
     - 21/0
   * - Degrees 4--20, added orders 25--32
     - 0.066358
     - 20/25
   * - Both degree and order above the cutoffs
     - 0.067057
     - 48/25

Quadrature splits every lower and upper Hodge knot. Orders 6 and 10
change the raw moment arrays by ``9.89e-9`` relative to their maximum;
test norms agree to ``2.96e-14`` relative. Changing native-coordinate
interpolation from order 12 to 8 changes the first two maxima by at
most 0.0000293 mV, and the added-order maxima by less than
``1.2e-9`` mV. Those controls distinguish an omitted test-space signal
from quadrature error. They do not validate all source integrals,
interfaces, low-order current tests or possible numerical directions.

The next justified comparison is a **coupled** cap-current and interface
extension, covering the detected order-25--32 band and the first omitted
meridional degrees, while retaining compatible potentials on both
boundaries. Lower meridional circulation errors must be tracked too;
they are not removed by the CF attribution. Retained and added current
tests, both boundary circulations and unchanged physical ribbons must
be compared on each re-solved state. Full magnetic energy and dynamic
checks still follow that steady comparison. This evidence favors a
representation limitation, but does not exclude another assembly or
formulation issue until the coupled independent checks converge.

Observer controls not used for attribution
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The initial global-SH upper observer did not reconstruct these traces
accurately enough: at degree 48 its worst edge reconstruction error
was 15.45 mV. Its sampled physical fields remain useful; its Hodge
split is not accepted. A subsequent chart observer interpolating
directly in latitude also failed an interpolation-order control.
Grazing nodes are strongly clustered in that coordinate: its maximum
sample-error amplification reached about ``8.4e5`` at local order 16.
Using the native Gauss coordinate lowers that amplification to 6.42.
This fixes the diagnostic interpolation, not the physical equations
or the saved solve. The failed controls and executed sources remain
archived; their decompositions must not be combined with the corrected
native-coordinate results as equally reliable evidence.

What the controls establish
---------------------------

The central confirmed numerical defect was the rounded upper Gram matrix:

.. math::

   F=W^{1/2}Z^{1/2}G,\qquad
   d=W^{1/2}Z^{-1/2}E_{\rm drive},\qquad
   P_{\rm load}=\|Fx\|^2\geq0.

On one cancellation-sensitive diagnostic direction, the stored matrix's
quadratic form is ``-0.01556``, while independent sampled physical work
is ``+0.0190000562``. The correction keeps the rectangular factor and
applies ``F.T @ (F @ x + d)``; it also evaluates homogeneous correction
actions directly instead of subtracting nearly identical total actions.
No eigenvalue shift, mode truncation or smoothing is used. The ideal
drive gives a finite grazing limit without dividing by the vanishing
normal background field. The lower Hall work is unchanged.

These are normalized diagnostic directions, not measured negative
physical power on the simulation. On the actual old state, replacing
the dense upper action changes its normalized residual by only
``4.29e-15``. The fix is real but does not explain the ribbon error alone.

.. list-table:: Independent exclusions and remaining limits
   :header-rows: 1
   :widths: 24 46 30

   * - Control
     - Completed evidence
     - What it does not establish
   * - Upper solve tolerance
     - Re-solving the existing upper block to ``8.08e-16`` residual changes critical ribbons by less than 2 nV.
     - The current/potential trial is not thereby spatially converged.
   * - Lower source inverse
     - Direct Green comparison gives at most 0.007565 mV error at the solve's rule, falling to 0.000641 mV on the finer rule.
     - These four arcs do not bound every lower-boundary error.
   * - Cap source contraction
     - Source-amplitude-first and unit-source Green integration agree within ``2.60e-11`` on selected cap components.
     - This is not a bound for the much smaller total field after cancellation.
   * - Source quadrature
     - Order 32 to 48 changes sampled actual fields by at most ``3.13e-7`` relatively, but weak directions by up to 0.00434.
     - Actual-state convergence does not certify every search direction.
   * - Upper work integration
     - Independent knot-split integration, refined at both endpoints, gives ``7.46e-9`` native upper-work residual. Its fixed-current voltage response is at most 0.002345 mV.
     - This does not bound the response of the entire coupled operator or replace a coupled re-solve.
   * - Background direction
     - At fixed fields and points, substituting the chart tangent changes critical ribbons by at most 0.0293 mV, but one lower loop by 0.157 mV.
     - This sensitivity test is not a replacement IGRF field or an interior-geometry convergence study.
   * - Alternative upper spaces
     - Knot-split spline, paired-current and leading-cusp/SH alternatives have completed. Angle splines improve a smooth manufactured test, not the coupled benchmark.
     - None consistently improves the independent benchmark checks. No replacement is adopted.

The coarse split-work discrepancy was localized predominantly to the
last polar panel, not the separating surface. Refining both polar and
grazing panels reduces it without changing any field or equation.
The completed attribution is ``upper-work-endpoint-summary-20261112``;
the direction sensitivity is ``boundary-direction-control-20261112``.
These controls narrow the remaining possibilities; they do **not**
identify a single proven cause of the coupled ribbon discrepancy.

The independent voltage reference attributes most critical-arc error to
the upper endpoint. Its own convergence and geometry limits are retained:
in particular, lower-equatorial tangency errors prevent a blanket global
reference-accuracy claim. Endpoint integration, source inversion, finite
trial approximation and geometry errors must not be conflated.

The 1,693-test IGRF-focused regression run passed before the factor was
added. The subsequent focused factor/energy/work/dynamic-reader run
passes 544 tests, including 18 factor cases. These suites overlap; their
counts must not be added or treated as physical trajectory acceptance.
The final focused NumPy regression repeat passes 516 tests; the nine
factor tests also pass after Ruff formatting. All calculations launched
for this work-attribution round are complete.

The detailed numerical results, failed trials, source hashes and driver
archives are preserved in the
:download:`2026-11-12 evidence snapshot <../validation/igrf_interface_transmission_2026-10-24/overview_2026-11-12T1645.rst>`
and :ref:`igrf-validation-controls`, including the later endpoint controls.
The current workflow and module
roles are in :ref:`igrf-validation-implementation`. The validation gates
below still require matching magnetic energy and independent dynamic
checks on one exact history.

Selected physical problem
-------------------------

The background field is fixed. The perturbation is linear, and the gap
neglects plasma inertia and displacement current while retaining magnetic
induction. Away from explicitly represented current sheets,

.. math::

   \nabla\cdot\mathbf b=0,\qquad
   \nabla\times\mathbf b=\mu_0\alpha\mathbf B_0,\qquad
   \mathbf B_0\cdot\nabla\alpha=0,

.. math::

   \mathbf E\cdot\mathbf B_0=0,\qquad
   \dot{\mathbf b}+\nabla\times\mathbf E=0.

FAC follows the actual traced background field, including its rate.
Separating surfaces carry explicit sheets. Radial quadrature endpoints
are not radial conducting field lines. The field below the ionosphere
is regular and potential; its magnetic energy is retained.

At the ionosphere, the magnetic jump supplies

.. math::

   \mathbf K=\mu_0^{-1}\mathbf n\times(\mathbf b^+-\mathbf b^-).

Here and at the upper sphere, :math:`\mathbf n=\widehat{\mathbf r}`
points away from Earth's centre; it is not the outward normal of the
gap at its lower boundary. The signs in the sheet jump and upper
outgoing-power convention use this choice consistently.

The sheet resistance and neutral-wind law determine tangential electric
field. The benchmark uses its stated nonuniform, **time-independent**
Pedersen/Hall loads and zero wind. Only the prescribed incoming drive
varies in its dynamic tests; the background, geometry and impedance
are also fixed. The tied interface potential depends on the load, so
time-varying conductance cannot simply be inserted while retaining a
fixed magnetic basis: for ``b=M(t)x``, Faraday contains both
``M xdot`` and ``Mdot x``. Such an extension is outside this benchmark's
validation, not an omitted term in its fixed-load equations.
Its field-aligned projection makes the lower scalar equation
degenerate at the magnetic equator; the code must not divide by a shifted
normal field or remove that region.

At the upper sphere, the prescribed reference drives a passive correction:

.. math::

   \mathbf g=-\mu_0^{-1}\mathbf n\times\mathbf b,\qquad
   \mathbf E_t=Z\mathbf g+
       (\mathbf E_{M,t}-Z\mathbf g_M).

Here :math:`Z` is the full tangential impedance, including its grazing
degeneracy. It is a selected local load, not an exterior magnetosphere
simulation or a guarantee of transparency to every exterior mode.
There is no independent clamp on the perturbation's normal magnetic
field. Ideality fixes the normal electric component where
:math:`\mathbf B_0\cdot\mathbf n\ne0`, including the drive contribution.
Grazing traces require their own compatible limit.

The fixed IGRF benchmark retains its declared upper load: density
2e-18 kg/m³ and Boris speed 1e6 m/s, with
:math:`v=|B_0|/\sqrt{\mu_0\rho+|B_0|^2/c_B^2}`. This is the specified
bounded-speed impedance for this experiment, not a gap density profile
or a claim that it is the physical Alfvén speed of a MAGE run. It is
held fixed in the recorded comparisons.

Induction maps the electric field through the gap via the complete
magnetic ribbon flux, including both current and potential fields.
Closed lines use both ionospheric loads; cap lines use the ionospheric
and upper loads. A gap density profile is not required to solve this
reduced problem. It would help assess its physical timescale regime:
fast reduced transients are not automatically controlled approximations
to finite-speed Alfvén propagation.

Representation and equations to check
-------------------------------------

Magnetic coordinates determine the volume field, current sheets and
boundary traces. The finite weak evolution is

.. math::

   H\dot x=-D x-f(t).

``H`` approximates the complete magnetic-energy form, including all
cross terms. Its numerical accuracy still needs independent checks.
``D`` contains the boundary work, including the nonsymmetric Hall terms;
``f`` is the prescribed drive. A steady solve uses :math:`D x=-f` and
needs no energy matrix.
The implementation saves the assembled work before attempting the
steady solve, so failed positivity or arithmetic checks remain inspectable.
Checking the symmetric part for dissipation does not replace the full
Hall-coupled system by a symmetric one.

Field lines are labelled by apex radius (through a transformed angle)
and geographic longitude at the apex. These are not standard magnetic
longitude or magnetic local time. IGRF tracing determines the two
endpoints; longitude is not held fixed along a field line.
Source quadrature nodes are integration points, not new state variables
or radial conducting paths.

The fixed separating surfaces satisfy the distributional conditions

.. math::

   \mathbf n\cdot[\mathbf b]=0,\qquad
   \mathbf n\times[\mathbf b]=\mu_0\mathbf K_{\rm sheet},\qquad
   \mathbf n\times[\mathbf E]=0.

A permitted magnetic sheet jump is not permission for a tangential
electric jump. Ribbon transport can carry a seed Faraday defect; it
cannot remove it. The electric boundary conditions and the complete
magnetic reconstruction therefore need independent checks together.

For a fixed oriented surface patch, the dynamic Faraday check is

.. math::

   \oint_{\partial S}\mathbf E\cdot d\mathbf l+
   \int_S\dot{\mathbf b}\cdot\mathbf n\,dS=0.

The magnetic rate comes from the saved ODE state and the magnetic
reconstruction, not a time difference adjusted to the electric field.
At steady state the flux-rate term vanishes. Current continuity is
checked against separately integrated volume FAC and sheet-line flux.
Upper/lower mapping and complete ribbon fluxes are additional checks,
not consequences of a small retained-matrix residual.

Which integrations are used
---------------------------

The production PFAC matrix still uses midpoint integration in radius:
map the FAC to each spherical shell along the main field, form its
horizontal-current harmonic response, and sum shell contributions.
Radial integration does not mean radial conducting field lines.
This matches the construction described in
`Laundal et al. (2025), Appendix C4
<https://angeo.copernicus.org/articles/43/803/2025/>`_.

The experimental IGRF implementation uses complementary forms:

* **Steady boundary work and the present endpoint checks:** surface
  Green integrals of the transported endpoint FACs and sheets, plus
  the free scalar potentials. No volume magnetic-energy integral is
  used to obtain these steady fields.
* **Poloidal magnetic reconstruction and part of its energy:** moments
  of the same currents on spherical shells, then radial Green
  integration. The remaining harmonic cutoff is an observer/energy
  approximation, not the degree of the transported FAC state.
* **Direct volume-source pairings:** field-line-adapted volume
  integration using current-flux conservation. With oriented flux
  :math:`F=B_0\cdot(X_u\times X_v)`, the measure is
  :math:`j\,dV=\pm\alpha |F|\,du\,dv\,dX` with each leg's orientation
  explicit. Integrating over labels gives a continuous current volume,
  not a finite set of wires. The along-line parameter follows curved
  traced lines; it is not a radial conductor.
* **Dynamic ribbon checks:** integrate the total magnetic rate through
  a field-line ribbon and compare with both boundary voltages. At a
  steady state the magnetic-rate term is zero.

Equivalent integral coordinates should give the same field only when
the physical sources, boundary continuation and representation are
matched. Their finite quadrature errors can differ greatly near a
turning point, sheet or close source/observation pair. Field-line
coordinates regularize the current-flux measure near grazing; shell
coordinates make harmonic radial continuation convenient. Neither
choice proves convergence of the finite trial spaces. FAC polynomial/Fourier resolution changes the current across field lines;
it is distinct from along-line quadrature, radial shell count or magnetic
spherical-harmonic cutoff. A volume quadrature change alone cannot repair
a steady endpoint defect.

How the Faraday comparison works
--------------------------------

For a retained lower scalar test, define
:math:`F=\int\chi\dot b_r\,dS`,
:math:`W=\int(\mathbf n\times\nabla_S\chi)\cdot\mathbf E\,dS`,
:math:`M=(H\dot x)_\chi` and :math:`W_a=(Dx+f(t))_\chi`. Then

.. math::

   F-W=(F+M)-(W-W_a)-(M+W_a).

The signed terms distinguish magnetic integration/representation,
electric-work integration, and the algebraic solve. The observer
adds the lower free potential, particular current, and upper/reflected
field once each. It checks the ODE's saved rate against independently
integrated physical fields; it does not infer a new rate from the
electric field or fit the solution to the discrepancy.

Independent observers must refine source, surface and volume integration
without changing the saved state. Agreement of two observers with a
shared fixed cutoff does not establish convergence in that cutoff.
At steady state the magnetic-rate term vanishes, so the lower loop,
endpoint mapping and current tests do not involve displacement current,
magnetic energy or time differencing. In dynamics, all three must be
checked on the exact same saved state and ODE rate.

Weak Faraday and logarithmic interface balance
------------------------------------------------------------

Distinguish the thin **ionosphere** from the **separating surface** in
the gap. Across the latter, neighbouring field lines meet different
loads: one returns to the conjugate ionosphere; the other terminates
at the upper boundary. The model permits a field-aligned sheet current
there. Its integrated strength is an unknown, not a peak current
density obtained by choosing a width. The current basis also admits
one logarithmic meridional profile on the closed side, with a freely
varying Fourier amplitude along the separator, alongside the regular
polynomials. It need not be excited in every solution. Subtracting
its polynomial projection gives independent, better scaled coordinates;
it does not smooth the physical current. A quadrature node close to the
footprint resolves an integral, not the physical thickness of the sheet.

In the November 17--18 coupled runs this logarithm is a **current**
coordinate. Its amplitude also supplies a particular lower surface-current
response. The two *independent* boundary magnetic potentials use
meridional splines and Fourier modes; their rates are not set by a steady
interface relation. They do not contain a separate analytic
:math:`x^2\log|x|` potential coordinate. The logarithmic Green kernel
used to integrate magnetic fields and energy is a third, distinct use:
it is not an assumption about the shape of the solution.

The 36-pattern run has 129 real longitude amplitudes for that one
closed-side profile among 21,621 volume and sheet current coordinates.
Applying the toroidal and degree-192 zero-normal poloidal current-flux
maps *only* to those solved amplitudes gives at most 0.1132 mV on the
twelve startup ribbons. This includes the polynomial projection
subtracted from the logarithm: it measures what that enrichment adds
at fixed other coefficients, not what happens if it is removed and the
system re-solved. See
``coupled-closed-log-current-resolved-ribbon-contribution-20261118.json``.

Conversely, a small contribution from the *solved* logarithmic current
does not mean its *equation* is satisfied. On the 33-pattern parent at
startup, the 129 logarithmic tests account for 99.994% of the squared
native current-work residual after division by the solver's coordinate
scales, but only 7.45% without that scaling. Neither number is a
percentage of physical voltage or energy. Removing the polynomial
counterterm explicitly gives a nonzero residual on the unit-amplitude
analytic log test (including its tied surface current); about 85% of
its squared residual is in longitude orders 0--4. These are large
scales *along* the footprint, not evidence for a particular width
*across* it. The appropriate causal test is to let that current respond
in the magnetic energy equation and remeasure independent ribbons,
with an ordinary FAC/sheet direction for comparison. See
``coupled-native-current-residual-log-coordinate-and-frequency-control-20261118.json``.

That comparison also has a simple necessary condition: a response
pattern can only change the twelve ribbon voltages in its own voltage
pattern. Test the two actual candidate directions (one logarithmic, one
ordinary FAC/sheet), including the response of all retained coordinates,
against the startup current-only test with the boundary normal rates
taken from the electric laws. Even allowing *arbitrary* amplitudes of
both directions, the degree-192 RMS defect could fall only from 16.68
to 16.18 mV (at most 3.0%). This is a bound for these two directions,
not for the whole current space or the total ribbon Faraday error. A
large scaled logarithmic row is not by itself a reason to add more
logarithmic shapes or to increase resolution near the sheet. See
``coupled-current-work-two-family-which-ribbons-can-change-20261118.json``.

For a scalar test :math:`\eta` compactly supported on the ionosphere,
put :math:`\mathbf K_\eta=\mathbf n\times\nabla_S\eta`. Integration by
parts gives

.. math::

   \int_S\mathbf K_\eta\cdot\mathbf E\,dS
   =-\int_S\eta\,\operatorname{curl}_S\mathbf E\,dS.

The lower-potential magnetic-energy row is correspondingly
:math:`-\int_S\eta\dot b_n\,dS`. Thus a consistently represented
potential row tests Faraday directly, including its magnetic rate.
Across an internal interface the identity includes any tangential
electric jump as a distributional curl; such a jump cannot be omitted.
One-sided compact tests avoid this issue and independently test the
ordinary local equation.

A scalar term :math:`x^2\log|x|` and its first derivative have common
zero limits at the interface. Its second derivative is logarithmic but
locally integrable. Integration by parts therefore retains its curl
without an additional delta term. The logarithmic coefficient balance
is not a new load law. In local orthonormal coordinates, with
:math:`\mathbf K=\nabla\psi+\mathbf n\times\nabla\chi`,
:math:`\Delta\psi=-j_n`, and :math:`\mathbf E_t=R\mathbf K`, it is

.. math::

   \dot\beta+2R_{yy}\chi_{\log}-R_{yx}j_{\log}=0,

where :math:`b_n\sim\beta\log|x|`,
:math:`\chi\sim\chi_{\log}x^2\log|x|` and
:math:`j_n\sim j_{\log}\log|x|`. This leading-order statement assumes
a fixed footprint, smooth coefficients and no singular imposed drive.
The magnetic coefficient belongs to the **total** field.

Finite Galerkin equations test only a finite set of functions. Small
retained weak residuals do not control every local derivative or
singular coefficient. Consequently, the restricted steady control is
not automatically a corrected discretization. Any stronger interface
condition must be reconciled with the weak equations and magnetic
energy, not appended without an equation-count and compatibility check.

Exact singular dynamic benchmark
--------------------------------

``manufactured_induction.py`` and its independent tests now provide an
explicit time-dependent example with an ionospheric sheet, volume FAC,
a separating FAC sheet and logarithmic normal magnetic field. It uses
Cartesian :math:`B_0=\mathbf e_z`, periodic :math:`x`, a gap
:math:`0<z<d`, and a potential lower half-space. Units have :math:`\mu_0=1`.
Define

.. math::

   A(x,z)=\sum_{n\ge1}\frac{e^{-n|z|}\sin(nx)}{n^2},\quad
   S(x)=\sum_{n\ge1}\frac{\sin(nx)}n,\quad a(t)=e^{-\lambda t},

.. math::

   T(x,t)=\frac{a}{h}\bigl(\lambda A(x,0)-2pS(x)\bigr),\quad
   \mathbf b=(-aA_z,T,aA_x).

Below the ionosphere set the toroidal component to zero. The magnetic
jump gives :math:`\mathbf K=(-T,2aS)` and the sheet law is
:math:`\mathbf E_t=\left(\begin{smallmatrix}p&h\\-h&p\end{smallmatrix}\right)
\mathbf K`, with :math:`p>0`, :math:`h\ne0`. Throughout the gap,

.. math::

   E_x=E_x(x,0)+z\lambda T,\qquad E_y=\lambda aA(x,z),\qquad E_z=0.

These fields satisfy ideality, force-free Ampere, solenoidality and
Faraday, including their interface jumps. The sawtooth :math:`S` supplies
the separating sheet; :math:`A_x(x,0)=-\log(2|\sin(x/2)|)` supplies
the footprint logarithm. At the upper plane a positive scalar impedance
and an explicitly manufactured, prescribed drive supply the boundary
law. The drive is not fitted to a numerical residual.

The code evaluates the infinite series by logarithms and the
`dilogarithm identity <https://dlmf.nist.gov/25.12#E9>`_, without smoothing
or a harmonic cutoff. Independent volume integration converges to the
Parseval energy with relative errors ``2.84e-6``, ``1.55e-8``,
``6.98e-11`` and ``2.98e-13`` at orders 12, 24, 48 and 96. Boundary
power balances the energy rate. A separately assembled one-mode
evolution reproduces the prescribed transient; ribbon flux rates are
nonzero and cancel endpoint voltages. Ordinary FAC integration alone
fails current continuity; including the independently computed sheet
measure restores it.

This establishes a consistent **example**, not the general IGRF result.
It does not reproduce the closed/open connectivity junction. Its
poloidal and toroidal fields are pointwise orthogonal, so it does not
validate the nonzero cross energies required in IGRF. The actual IGRF
same-trajectory validation remains a separate gate.
Finite energy also does not imply a bounded perturbation at the exact
idealized footprint. Pointwise small-perturbation claims there are not
justified; physical comparisons must specify resolved observables.

Validation gates
----------------

1. **Independent steady closure.** On the new saved state, evaluate both
   physical boundary laws, endpoint mapping, interface traces and
   resolved-scale Faraday/current balances. Vary spatial representation
   and integration accuracy separately. A fixed-current correction is
   not a substitute for this coupled check.
2. **Matching magnetic energy.** Establish adequate accuracy for the
   same potential/current space and relevant mixed directions. Include
   every cross term and the lower ball. Separate source interpolation,
   quadrature and harmonic-tail effects, and report raw reciprocity
   defects. Positivity or a small whole-matrix norm alone is insufficient.
3. **One dynamic trajectory.** Re-solve with the accepted work and energy
   forms, then independently check boundary Faraday, complete ribbon
   induction, volume/sheet currents and full energy on that exact
   history. Reports must identify it by hash; an older trajectory's
   checks cannot validate its replacement.

The dynamic input reader rejects a checkpoint explicitly marked
``preconditioner_only``. Such a matrix can accelerate the independently
evaluated steady equations, but cannot become the physical evolution
operator merely because that steady correction converged. The coupled
step experiments have matching discrete work and energy operators;
their independent physical validation is reported above.

It also rejects the explicitly ``steady-only`` interface controls,
which remove free logarithmic potential curvature using a steady
condition. An earlier trial explicitly enriched the potential with that
curvature. Its restricted steady checkpoint cannot be evolved as if the
removed directions were present. This historical guard does not describe
the joined spline potentials used in the current coupled runs.

Both dynamic boundary-patch observers now take an explicit
``--longitude-width`` in radians, defaulting to ``pi/24`` independently
of the trial. Previously their width was ``pi/M_lower``, so refining
the model also changed the physical observable. The old sources are
archived in ``dynamic-patches-before-fixed-width-20261112.tar.gz``;
historical results retain their original patches. Eight regressions
check unchanged bounds at two model resolutions, with default and
explicit widths, on both boundaries. The updated dynamic-validation
suite, including the steady-only input check, passes 82 tests. This
repairs future convergence comparisons,
not the current fixed-scale steady ribbon discrepancy.

Acceptance concerns specified observables at spatial scales resolved
by the discretization, not pointwise accuracy tens of metres from an
idealized singular footprint. Near-interface probes remain useful stress
tests; they must not be silently discarded or treated as the only
physical observables. Numerical uncertainty and the chosen spatial
scales must accompany any eventual accuracy claim.

There is no demonstrated algebraic overdetermination, but convergence
and complete electric reconstruction have not been established either.
A finite weak evolution or a discrete energy identity is not a proof
that every solution satisfies the continuum ideal induction problem.
Passing the reduced equations would also not establish physical accuracy
on timescales where neglected inertia or propagation matters.

The noninductive limit and what it does not establish
------------------------------------------------------

For a steady **complete** perturbation, Faraday gives
:math:`\nabla\times\mathbf E=0`. On a regular simply connected region,

.. math::

   \mathbf E=-\nabla\Phi,\qquad
   \mathbf B_0\cdot\nabla\Phi=0.

Thus the potential is constant along each connected background field
line. With shared line labels :math:`q=(q^1,q^2)` and endpoint Jacobians
:math:`J_k=\partial\mathbf x_k/\partial q`, the mapping is

.. math::

   \Phi_2(q)=\Phi_1(q),\qquad
   J_2^T\mathbf E_2=J_1^T\mathbf E_1=-\nabla_q\Phi.

This is conventional potential mapping, not equality of Cartesian
electric components. Separately reconstructed sphere potentials have
independent constant gauges, which must be reconciled globally. Across
separating interfaces, distributional Faraday still requires compatible
tangential traces; patchwise curl-free fields alone do not establish it.
The same result follows by setting the complete ribbon-flux rate to
zero in equation (27) of
`Laundal et al. (2025) <https://angeo.copernicus.org/articles/43/803/2025/>`_.
Neither the steady magnetic field nor its FACs need vanish.

The resulting steady boundary problem has the same current continuity,
sheet law and upper impedance as the inductive problem. It is **not**
automatically the conventional problem with prescribed upper FAC or
prescribed magnetospheric potential: these are different boundary data.
Nor does a local memoryless impedance become an exact connected exterior
when induction is removed. Its nonreturning approximation and the
closed/cap connectivity junction remain part of the selected model.

For fixed geometry and loads, the finite frequency-domain equation is

.. math::

   (D+i\omega H)\widehat x=-\widehat f.

The limit :math:`\widehat x\to-D^{-1}\widehat f` requires a well-posed
steady problem on the physical, gauge-fixed space and a bounded magnetic
response. It is not a uniform-limit proof at degenerate interfaces or
for undamped modes. Small frequency compared with an Alfvén frequency
alone is insufficient; the resistive magnetic relaxation also matters.
Neglected gap inertia has its separate physical timescale restriction.

``test_slow_induction_recovers_the_independent_mapped_potential_solution``
checks the actual loaded-gap solver against an independent electrostatic
solution for uniform oblique background fields, Hall resistance and both
polarities. For horizontal Fourier wavevector :math:`k`, constant load
admittance :math:`Y`, sheet resistance :math:`R` and lower electric drive
:math:`f`, current continuity and potential mapping give

.. math::

   \mathbf E_t(0)=k\,
       \frac{k^TR^{-1}f}{k^T(R^{-1}+Y)k},\qquad
   \mathbf E(z)=
       e^{-i(k\cdot B_{0t}/B_{0z})z}
       \begin{pmatrix}k_x\\k_y\\-k\cdot B_{0t}/B_{0z}\end{pmatrix}
       \frac{k^TR^{-1}f}{k^T(R^{-1}+Y)k}.

Approaching zero Laplace frequency along both a real and a complex ray,
the solution approaches these electric fields and sheet currents at
first order, with bounded magnetic fields. The 33 related loaded-gap,
coordinate-mapping and common-potential work tests pass. This checks
a nontrivial limit of the selected equations, not the IGRF junction or
the current curved discretization.

A steady ribbon discrepancy cannot be repaired by changing the magnetic
energy matrix alone: its term is zero in the steady equations. The
decisive curved comparison is therefore with an independently converged
voltage/current solution using **identical** loads, geometry and interface
conditions, followed by magnetic reconstruction. Neither construction's
automatically satisfied identities count as independent validation.

The electric-reconstruction question
------------------------------------

For a fixed background and a vector potential of the **complete**
perturbation, :math:`\mathbf b=\nabla\times\mathbf A`, a local Faraday
solution has the form

.. math::

   \mathbf E=-\dot{\mathbf A}-\nabla\Phi,\qquad
   \mathbf B_0\cdot\nabla\Phi=-\mathbf B_0\cdot\dot{\mathbf A}.

This provides a concrete compatibility audit, not another evolved
fluid variable. Boundary normal Faraday makes
:math:`\mathbf E_t+\dot{\mathbf A}_t` locally a surface gradient.
Integrating the second equation along a field line must recover the
potential difference required by its two boundary traces; the complete
ribbon test measures the corresponding voltage compatibility without
choosing a gauge for :math:`\mathbf A`.

These local statements do not prove global reconstruction. One must
also reconcile traces across the separating surfaces and any nontrivial
loop periods. In particular, a particular potential tied to FAC is
not an equation setting the dynamic logarithmic Faraday contribution
to zero. The independent potential must be able to represent its share
of the response on the scales being tested. A magnetic test space must be rich enough
to impose the required boundary, field-line and interface compatibility;
a small retained-matrix residual alone cannot establish that fact.

Surface Faraday versus full steady Faraday
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The ionospheric surface equation is
:math:`\dot b_r=-\operatorname{curl}_S\mathbf E_t`. At steady state
it tests only the radial component of :math:`\nabla\times\mathbf E`.
The lower potential work rows impose its weak form; a small residual
there does not establish the other two components or even convergence
of the surface curl outside the retained test space.

A genuinely steady gap requires the full curl to vanish. In spherical
coordinates, its two tangential conditions immediately above the sheet
are

.. math::

   \partial_r(rE_\theta)=\partial_\theta E_r,\qquad
   \partial_r(rE_\phi)=\frac{1}{\sin\theta}\partial_\phi E_r.

These determine radial derivatives through the gap problem, not two
additional independent ionospheric boundary data. The current work
equations supply endpoint compatibility; independent ribbons test it.
Surface loops test the radial Faraday equation already required by the
original :math:`b_r` evolution. A failed surface loop is therefore not
merely an extra condition introduced by FAC induction.

The distinction can also be seen without choosing spherical components.
On a regular field-line chart :math:`\mathbf x(q^1,q^2,s)`, ideality
makes the electric one-form
:math:`\mathbf E\cdot d\mathbf x=e_1\,dq^1+e_2\,dq^2`.
Full steady Faraday then requires

.. math::

   \partial_s e_1=\partial_s e_2=0,\qquad
   \partial_{q^1}e_2-\partial_{q^2}e_1=0.

The surface equation tests the last condition. Matching endpoint
one-forms allows an extension constant along each field line, which
satisfies the first two. This is a local reconstruction argument,
not a proof at grazing points or separating interfaces; their traces
and any global loop periods must also agree.

The finite steady solver seeks to set every retained induction/work row
to zero, not three pointwise curl components. Once the boundary fields
are gradients, the current-test rows have the transparent form

.. math::

   \int_{S_I}\mathbf K_v\cdot\mathbf E_I\,dS
   +\int_{S_M}\mathbf g_v\cdot\mathbf E_M\,dS
   =-\int_{S_I}\Phi_I j_{r,v}\,dS
   +\int_{S_M}\Phi_M j_{r,v}\,dS.

Here :math:`v` labels an admissible magnetic test field, with
:math:`\nabla_S\cdot\mathbf K_v=-j_{r,v}` below and
:math:`\nabla_S\cdot\mathbf g_v=j_{r,v}` above. Current transport
turns this into endpoint-potential differences weighted by test FACs;
closed lines connect the two terms on the lower sphere. Separating
sheet contributions are included distributionally. A finite current
space tests only finitely many such differences. Thus neither a small
work residual nor surface Faraday alone certifies full steady Faraday.

The cached two-boundary source/work maps have a direct analytic test of
this distinction. For a unit dipole, let
:math:`\psi=(x^2+y^2)/r^3` and
:math:`\Phi=\psi^2\cos(2\varphi)=(x^4-y^4)/r^6`.
Its Cartesian gradient gives a curl-free electric field satisfying
:math:`\mathbf E\cdot\mathbf B_0=0`, independently of any assembled
operator. The sum of lower and upper work converges to zero for volume,
sheet and logarithmic current tests. Multiplying only the upper
potential by 0.75 preserves both surface curls but produces a 25-percent
cap/sheet work mismatch. This verifies sensitivity to missing endpoint
compatibility; it is not validation of an IGRF solved state. The test is
``test_common_ideal_voltage_annihilates_complete_current_work``.

In particular, :math:`\dot b_r=0` alone need not mean a steady magnetic
state: a changing FAC-associated tangential field can still require
nonzero tangential curl. The inductive extension retains this evolution
and the complete ribbon-flux derivative. The original DynaMIT mapping
neglects the ribbon correction when passing from equation (27) to (29)
of `Laundal et al. (2025)
<https://angeo.copernicus.org/articles/43/803/2025/>`_. This distinction
does not involve restoring displacement current.

Why the independent steady voltage is a meaningful comparison
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This comparison has a constructive interpretation, conditional on
current continuity and the required interface traces. For
:math:`\mathbf E=-\nabla\Phi`, field-line constancy of :math:`\Phi`
gives ideality and full steady Faraday. The boundary laws then give
:math:`\mathbf K` and :math:`\mathbf g`. Their divergences must supply
the same transported FAC:

.. math::

   \nabla_S\cdot\mathbf K=-j_r(R_I),\qquad
   \nabla_S\cdot\mathbf g=j_r(R_M).

Suppose a solenoidal particular magnetic field already carries these
volume and separating-sheet currents, with potential continuation
below the ionosphere. Subtract its boundary loads from the required
ones. If the current and interface conditions hold, both differences
are divergence-free on their complete spheres, and can be written
:math:`\delta\mathbf K=\widehat{\mathbf r}\times\nabla_S\chi`
and :math:`\delta\mathbf g=\widehat{\mathbf r}\times\nabla_S\zeta`.
They can be supplied by a current-free correction
:math:`\delta\mathbf b=-\nabla\psi`, with

.. math::

   \psi^+-\psi^-=-\mu_0\chi,\qquad
   \partial_r\psi^+=\partial_r\psi^-\quad (r=R_I),\qquad
   \psi(R_M)=\mu_0\zeta.

For example, put :math:`s=R_M/R_I`. For every harmonic of degree
:math:`\ell\ge1`, use
:math:`\psi^+=A(r/R_I)^\ell+D(R_I/r)^{\ell+1}` in the gap and
:math:`\psi^-=C(r/R_I)^\ell` below. The three conditions give

.. math::

   D=-\frac{\mu_0\ell}{2\ell+1}\chi,\qquad
   A=s^{-\ell}(\mu_0\zeta-Ds^{-\ell-1}),\qquad
   C=A-\frac{\ell+1}{\ell}D.

Thus the two scalar boundary corrections do not overdetermine this
magnetic continuation. The normal magnetic field is an outcome, not
an additional prescribed trace. Constant scalar gauges add no field.
The modal jump, normal continuity and outer trace are checked
symbolically in ``test_igrf_manufactured_closure.py``.

This argument does not prove convergence of the current reconstruction
or existence of a sufficiently regular voltage solution at degenerate
loads. Singular interface traces must satisfy the distributional
conditions, not just patchwise current continuity. It explains why an
independently converged voltage/current solution would test the steady
formulation, while still requiring magnetic, energy and dynamic checks.

Implementation and evidence
---------------------------

The active workflow is indexed separately from its development history.
The dated directories retain their paths because current numerical code,
saved provenance and reproducibility commands still depend on them.
A dated module is not automatically obsolete.

.. toctree::
   :maxdepth: 1

   igrf_validation_implementation
   igrf_validation_plan
   igrf_validation_controls
   igrf_validation_history
