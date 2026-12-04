.. _igrf-closed-current-validation:

Closed-current Faraday validation
=================================

A smooth upper-boundary gradient switches on while the lower law
and both normal magnetic rates have zero increment. An ideal circuit
on two closed IGRF lines therefore has zero incremental loop voltage:
the applied gradient does no work on it. This is a test of the
magnetic **rate at the switch**, not of a later time history.
The finite-footprint circuits below independently measure the field.
One represented control is identified explicitly; it is not a held-out
validation circuit. See the :ref:`full-model gates <igrf-validation-plan>`.

**Current result: the switch fails on finite 250 km circuits at the
tested field resolutions.** At geographic poloidal degree 96, the 32 held-out
circuits give **8.54 mV RMS** in the two-field solve and **9.16 mV RMS**
after three more physical currents are released. At degree 128 they give
**9.74 and 11.01 mV RMS**, respectively. The required value is zero.
Even if the three additional amplitudes are chosen to minimize the voltage,
keeping only the two base work equations leaves at least **7.15 mV RMS**
at degree 96 and **8.34 mV RMS** at degree 128.
This is a limit of these five current patterns, not a lower bound on every
IGRF solution. A :ref:`fixed-current comparison <igrf-five-field-radial-work>`
identifies why the old radial representation misjudged their magnetic work;
repairing that error does not repair the observed voltage.

On the same five-field rate, the independently traced voltage and the
work of smooth, charge-balanced test currents agree on the **nonzero**
signal. Across 16 matched circuits they give **8.164 and 8.087 mV RMS**.
The RMS of their *signed sitewise difference* falls from 6.277 to
**0.269 mV** as the test density is refined. Thus the coarse test was
misleading, but the measured Faraday discrepancy is not an artefact of
tracing those circuits.

At geographic poloidal degree 96 the complete solution of the
**304 retained current equations cannot pass either**: two independently
traced, signed combinations require at least **13.17 mV RMS** across
the 32 circuits, regardless of the remaining amplitudes. An independent
one-shell error bound gives 13.16 mV. The five-field result can be
smaller because two of its patterns are **outside** those 304 currents.
This rules out incomplete iteration in the retained space, not a
different magnetic representation or the continuum boundary law.

The :ref:`earlier unrestricted 304-current comparison <igrf-304-measured-switch>`
and the :ref:`whole-gap toroidal correction <igrf-whole-gap-radial-control>`
answer a different question: with the *old poloidal work* retained, even
the unrestricted corrected-toroidal solution leaves at least **4.65 mV RMS**
on the remeasured circuits. That bound cannot be carried over when both
parts of the magnetic work change. No same-trajectory claim follows from
any of these switch tests.

**The two current families together do not pass the switch test.**
At 202 patterns, sixteen held-out 250 km circuits give **9.17 mV RMS**
on the fixed drive. Re-solving with three short-wavelength longitude
FACs gives **8.45 mV**; with three finer apex-height FACs, **183.55 mV**;
with all six and their mutual magnetic work, **181.83 mV**. Every site
gets worse in the joint solve. The finer geographic observer of a
separate 100 km circuit gives **−45.27, +35.08, −162.51 and −81.33 mV**,
respectively. The height directions carry much of the missing current
work on the parent but do not converge the measured flux on the new
rate. See the :ref:`controlled current and field comparison
<igrf-narrow-footprint-work>`. This rejects the tested enrichment as
a route to validation; it does not establish a contradiction in Faraday's law.

**Is the discrepancy just in the way a circuit is measured?** On
the unchanged 202-current rate, independently measured smooth FAC
equations reproduce the nonzero 250 km voltages when their test
densities are resolved in *both* apex height and longitude. The
remaining differences are **0.24 mV RMS in height and 0.29 mV in
longitude**, versus physical signals of **8.81 and 7.76 mV**.
This resolves the observation-versus-equation distinction on that
field; it does not converge the solution. See the
:ref:`crossed source-space comparison <igrf-circuit-source-resolution>`.
There is also a large, independently measured distinction between the
available and retained currents: the native 24-cell/order-80 basis
leaves **at most 1.86% of any individual test's squared magnetic
norm** unrepresented, whereas the 208-pattern trial leaves 68–93%.
These are bounds on the representation of tests, not solution errors.

Completing the 12-cell longitude-mean and order-one current sector
also fails to close Faraday. On **32** distinct held-out circuits the
fixed-drive RMS is **8.75 → 8.72 → 8.69 mV** at 202, 208 and 220
currents. Even arbitrary values of the 18 added amplitudes, subject to
the original 202 work equations, cannot reduce the RMS below **3.13
mV** on these meshes. See the :ref:`physical results and attainable
voltage bound <igrf-complete-broad-release>`.
For **every nonzero mixture** of the sixteen matched test fields, at
least 57.9% of its squared magnetic norm remains outside the 220-current
space. In the complete native source family, an explicit projection of
the same currents leaves at most 1.87%. This identifies a loss caused
by compression, not a need to resolve the field within metres of a sheet.

**Earlier current-space refinements:** the switch still failed Faraday
on two independent rings of eight 250 km circuits. With 169 → 172 → 184 → 193 → 202
free current patterns, the fixed-drive RMS is **63.19 → 48.15 →
25.62 → 16.91 → 9.17 mV** over all sixteen sites. The :ref:`latest
change <igrf-202-current-release>` improves the RMS over the full
three-drive span, not every site. The :ref:`earlier 172-to-184
comparison <igrf-band-release>` and the 184-to-193 release were
each tested at seven poloidal degrees with the currents re-solved.
Refining the toroidal work from 96 to 128 meridional intervals cannot
remove the **184-pattern** residual, even if all its amplitudes readjust:
the :ref:`full finite-space enclosure <igrf-shell-observation-witness>`
is 25.25–26.19 mV on the fixed drive, for the same ring observations.
At 193 patterns the full finer-work bound also excludes zero for
every nonzero drive mixture. See the :ref:`current-family comparison
<igrf-current-family-release>` for what does and does not improve.
Both rings separate their footprints in apex longitude. A distinct
:ref:`matched two-direction experiment <igrf-matched-ribbon-directions>`
gives 11.87 mV RMS in longitude and 19.13 mV in apex height at
193 patterns with the geographic toroidal field. On both native field
meshes the fixed-drive 193-to-202 comparison improves in both
directions (height 16.50 → 8.81 mV; longitude 11.85 → 7.77 mV).
The absolute height voltage remains sensitive to geographic cutoff.

On the remote 100 km circuit the finer toroidal work cannot remove
the 202-pattern residual either. At the same geographic observer,
the 193- and 202-pattern intervals are disjoint: **−21.75 to −21.46
mV** versus **−45.39 to −45.29 mV**, allowing every amplitude to
readjust. With the finer work and finer ring observers, the 250 km
two-ring RMS **decreases**, from 16.90–17.00 to 9.10–9.13 mV.
The :ref:`physical footprint test
<igrf-narrow-footprint-work>` separates a missing contribution to
the absolute voltage from the change between the two solved rates:
the projected work approaches zero, but it had been cancelling a
roughly −58 mV contribution from the rest of the physical footprint.
At 202, a wider, independently measured bank of smooth current tests
recovers **−40.66 mV** of the native physical circuit's **−44.83 mV**.
Thus the discrepancy is visible in admissible current equations not
enforced by the reduced solve, not only in observing the compact loop.

The last nine current patterns were selected by the current equations,
not the measured voltages. Before solving for their amplitudes, keep
the 193 parent work equations satisfied and allow every possible
combination of those nine responses. On the original sixteen longitude
circuits at this work and field resolution, at least **3.33 mV RMS**
of the parent's 16.91 mV lies outside their response span on the
fixed drive. The :download:`pre-solve bound <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-family-response-limit-both-rings.npz>`
is an attainable-space limitation for this discretization and
observer. The actual 202-pattern re-solve gives 9.17 mV, not 3.33.
It worsens the signed 100 km remote circuit at *both* independently
tested toroidal cutoffs. The bound is not a result for that circuit
or the apex-height direction, or a failure of the continuum equations.

In the earlier source refinements, the primary ring's fixed-drive RMS rose from
**70.48 to 150.86 mV** at 93 to 96 patterns. From that same parent,
three unit-FAC response directions give **141.99 mV**; three directions
from the distributed closed-current equations give **81.88 mV**.
Both are fully free 99-pattern solves under the same boundary laws.
Adding both sets of directions gives **80.57 mV** at 102 patterns.
The source of the earlier increase is specific: with the new original
currents present, releasing the earlier twelve FAC amplitudes alone
gives 13.04 mV, but releasing only the newest three gives 137.99 mV.
The small held-FAC result is **not** a solution of all current equations.
Work on the actual curved test FACs gives **150.859 mV**, versus
**150.861 mV** from the ribbon perimeters. At the same rates, projecting
the test *currents* onto the existing periodic FACs recovers the signed
eight-site voltage vector to **5.72 mV RMS**. Most of the failure at
this field resolution is already present in available current equations
that the reduced solve does not enforce.
The :ref:`controlled releases <igrf-ring-response-limit>` below distinguish
this feedback from the applied boundary drive and from error in observing
the enclosed currents. No full dynamical IGRF validation is claimed.

.. _igrf-known-electric-curl:

A known electric curl on the actual held-out circuits
-----------------------------------------------------

Can a small error in the traced field lines look like the measured
Faraday defect? Use the **same** three upper gradients and the same
sixteen matched 250 km circuits, but put a known electric field
through the observations before interpreting a solved magnetic rate.
The first, represented control is excluded throughout.

Write :math:`E=v\times B_0`, where :math:`v` parametrizes an electric
field, not a new fluid velocity. A linear radial lift matches the
prescribed upper gradient and vanishes at the lower boundary.
Adding :math:`(1-x^2)P_k(x)Y_{\ell m}\,\hat e_j` to :math:`v`,
where :math:`x` runs from −1 to +1 across the gap, changes neither
boundary value. Choose the coefficients by minimizing
:math:`\int |\nabla\times E|^2\,dV`; the fit uses **no** measured
circuits or magnetic rates. For a compatible force-free switch,
integration by parts and ideality give

.. math::

   \|\dot b\|^2
       =\langle-\nabla\times E,\dot b\rangle
       \le \|\nabla\times E\|\,\|\dot b\|.

Thus each field gives an upper bound, whether or not its curl is
force-free. On the fixed drive, its directly integrated squared norm
is **10.46, 4.21 and 2.01 times** the 220-current magnetic work for
the linear lift, degree 8/six radial shapes and degree 12/six shapes.
Across all mixtures of the three drives the last ratio is **1.88–2.14**.
Reintegrating that frozen field on a 44-degree angular grid with 32
radial nodes changes the squared norm by less than
:math:`2.0\times10^{-12}` relative for every mixture, compared with
40/24. The reported bound uses the field itself, not a subtraction
of fitted quadratic forms or the size of the auxiliary coefficients.
In a shell with :math:`B_0=\hat r/r^2` and degree-one upper gradients,
one quadratic radial correction recovers the exact FAC rate's work
and stationarity on every trial variation. The IGRF result is an
inequality, not that analytic equality: the extra work known to be
required by the sixteen circuits is only
:math:`3.31\times10^{-11}` of the measured magnetic work on the fixed
drive. Global energy agreement cannot replace local Faraday checks.

**Trace the known fields.** Ideal electric work can enter a fitted
leg only through its transverse displacement:

.. math::

   |V_{\rm path}| \le \|E\|_\infty
   \sum_{\rm lobes,legs}\langle |\hat B_0\times\partial_f x|\rangle .

The average uses the normalized physical footprint and :math:`df`.
The tangential electric field on the lower return arcs is zero.
Summing the per-leg RMS lengths instead gives a conservative
Cauchy–Schwarz upper estimate of **0.0081–0.232 m** per circuit.
Increasing the footprint/along-line integration orders from 10/18 to
14/26 changes it by less than 0.000018 m. For tangency error *alone*
to explain each measured 220-current voltage, the peak ideal electric
field would have to reach at least **8.4–448 mV/m** depending on the
circuit (median **101 mV/m**). This is not an assumed bound on the
unknown physical field. The two smooth electric witnesses sampled
below 2 mV/m and give **0.00023 and 0.00051 mV RMS** signed path work,
against **8.21 mV RMS** measured on these sixteen circuits.

**Observe the magnetic curl independently.** Expand the linear lift
as :math:`E=A Y\hat r+P\nabla_\Omega Y+T\hat r\times\nabla_\Omega Y`.
Adding :math:`\nabla(r P Y)` to :math:`-E` supplies separate vector
potentials for the poloidal and toroidal parts of :math:`-\nabla\times E`:

.. math::

   A_{\rm pol}=-T\,\hat r\times\nabla_\Omega Y,\qquad
   A_{\rm tor}=[(rP)'-A]Y\hat r .

Their signed perimeter integrals are each **21.63 V RMS**, but their
sum agrees with the negative Cartesian electric line integral to
**0.000000048 mV** at the worst fixed-drive site. Feed the prescribed
volume current :math:`[(rT)''-\ell(\ell+1)T/r]/r` into the *native*
poloidal Green observer on all 416 source nodes. The result differs
from the independent poloidal perimeter by **0.00705 mV RMS**, at
most **0.0194 mV**. The worst discrepancy over individual drive
columns is 0.0322 mV. This tests the sign, magnitude and cancellation
for a smooth nontrivial magnetic rate. It does **not** establish the
same accuracy for the solved FAC/sheet field.

On the same known toroidal field, use the native 191 radial nodes but
evaluate the angular potential directly. The error is **0.00291 mV RMS**
with footprint quadrature 14. Splitting the radial integral at each
lobe's actual support edges and using radial order 14 reproduces the
independent toroidal perimeter integral within :math:`1.4\times10^{-9}` mV
at every fixed-drive site. The combined native poloidal and native-radial
toroidal measurement differs from the negative electric work by
**0.00815 mV RMS**. This isolates the radial rule; it does not
exercise the joined-shell angular Poisson inverse. A separate test
puts the analytic :math:`j_r=-\Delta_S\chi` and the weak gradient
of :math:`\chi` through that inverse, with neither load formed by
applying the trial matrix to a prescribed solution. All 181 native
radii crossed by a test lobe are included; the remaining ten have
zero test flux. With the native poloidal and toroidal observers
together, the error against the Cartesian electric integral is
**0.00815 mV RMS** on the sixteen fixed-drive paths, at most
**0.0211 mV**. The worst error for any single drive column is
0.0295 mV. Using the two independent angular loads changes a voltage
by at most :math:`2.6\times10^{-9}` mV. This checks the complete
observer on a *known smooth field*, not on the unknown solution.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/matched-apex-directions-250km-20261203-known-curl-and-tracing.png
   :alt: At every site, explaining the magnetic result by tracing alone
         would require a larger peak electric field than sampled in
         either smooth trial. A known magnetic field gives a much
         smaller measurement error than the solved magnetic residual.

   Left: the peak-field requirement is a lower estimate, not a measured
   electric field. Right: the 8.21 mV solved residual and the two
   manufactured controls concern different fields on the same paths.

:download:`Electric witnesses, independent curl Grams and magnetic comparison
<../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-1-switch-ideal-electric-comparison.npz>`;
:download:`directed leg work and transverse lengths on three integration rules
<../validation/igrf_interface_transmission_2026-10-24/matched-apex-directions-250km-20261203-geometric-length-bound.npz>`;
:download:`signed perimeters, native poloidal observation and four toroidal radial rules
<../validation/igrf_interface_transmission_2026-10-24/matched-apex-directions-250km-20261203-known-ideal-curl-radial.npz>`;
:download:`all crossed native shells and complete magnetic-versus-electric voltages
<../validation/igrf_interface_transmission_2026-10-24/matched-apex-directions-250km-20261203-known-curl-native-poisson-whole-observer.npz>`.

The two drivers are
:download:`ideal_switch_energy.py <../validation/igrf_interface_transmission_2026-10-24/ideal_switch_energy.py>`
and :download:`ideal_ribbon_observation.py <../validation/igrf_interface_transmission_2026-10-24/ideal_ribbon_observation.py>`.
The latter's ``trace`` command measures paths, ``curl`` tests the
magnetic reconstruction, and ``shells`` applies the native Poisson
inverse to the analytic source on specified native radii. ``balance``
checks the input hashes and requires each crossed radius exactly once
before reporting the integrated result. Radii above the largest apex
have zero *test flux*, not necessarily zero magnetic energy.

.. _igrf-electric-boundary-volume-work:

Nonzero upper-boundary work and zero-work interior tests
---------------------------------------------------------

The closed ribbons above have zero applied voltage. Can the reconstructed
FAC and sheet fields also recover a *nonzero* prescribed voltage with the
right sign? For an actual magnetic test field :math:`b`, let
:math:`j=\nabla\times b` in switch units. The ideal electric lift is zero
below, and its upper trace is :math:`+\nabla_S\Phi`. Integration by parts
twice (in the volume, then on the upper sphere) gives

.. math::

   \int_V(-\nabla\times E)\cdot b\,dV
   = \int_{S_+}\Phi j_r\,dS-\int_V E\cdot j\,dV
   = \int_{S_+}\Phi j_r\,dS .

The last equality requires that the volume **and sheet** currents are
parallel to the main field. No time differencing, displacement current
or exterior field enters this test. Use the three electric drives
against all three independently reconstructed magnetic-rate fields on
each of the 184- and 193-current solutions, not just diagonal powers.
The volume measurement does not use the applied load. It pairs
:math:`-T` with the horizontal DF current and :math:`(rP)'-A` with
:math:`j_r` in the full reconstructed current. Repeating the poloidal
part against the magnetic Green field instead agrees to
:math:`4.72\times 10^{-13}` relative on each total rate.

The volume and applied boundary work differ by
:math:`2.84\times10^{-7}` and :math:`2.95\times10^{-7}` of the respective
boundary-work matrices (Frobenius norms). Taking the signed difference
of the two solutions **before** comparing gives **0.248%** of the much
smaller change in applied work. This check would expose a common sign
or normalization error in the driven fields. It cannot certify the
millivolt-scale closed-circuit residuals.

An independent interior check sets the radial envelope of the same
electric field to :math:`4s(1-s)` or :math:`4s(1-s)(2s-1)`, where
:math:`s=(r-a)/(R-a)`. Both traces, hence both applied works, are now
zero. The two magnetic contributions should cancel: the residual is
less than **0.078%** of the sum of their separate norms on either total
solution, but **8.2–9.6%** on the much smaller solution change. The
reference is the nonzero contributions being cancelled, not a division
by a zero expected answer.

For localization, use :math:`16u^2(1-u)^2` on each radial integration
panel separately and zero elsewhere (:math:`u` runs from 0 to 1 on the
panel). The value and first derivative join continuously; each test has
zero applied work. Both totals and their difference have the largest
absolute residual on :math:`1.14016<r<1.20013`. The toroidal integration
uses nine nodes on this panel without splitting at the three internal
knots of the finest current family. Resample the physical currents at
each new radius; interpolating the same nine samples would not test
the integration error.

**Change only the radial integration of the crossing current.** At the
central native radius the degree-208 current reproduces the archived
coefficients exactly. Computing its degree-34 part in a separate
degree-34 transform changes the current norm by :math:`2.03\times10^{-9}`
relative; including the constant harmonic does not change this result.
Use freshly evaluated degree-34 fields for *all* four rules below.
This degree contains the entire smooth electric test, not the entire
physical magnetic field. Each rule repeats the same native point.
The horizontal-current work and all solved amplitudes are held fixed.

.. list-table:: Zero-work residual on the identified panel (dimensionless Frobenius norms)
   :header-rows: 1

   * - Crossing-current integration
     - 193-current total
     - 193 minus 184
   * - Original, nine nodes
     - :math:`1.168\times10^{-3}`
     - :math:`5.632\times10^{-5}`
   * - Unsplit, twelve nodes
     - :math:`1.249\times10^{-4}`
     - :math:`3.069\times10^{-6}`
   * - Four knot intervals, six nodes each
     - :math:`6.589\times10^{-6}`
     - :math:`2.819\times10^{-7}`
   * - Four knot intervals, twelve nodes each
     - :math:`3.413\times10^{-6}`
     - :math:`2.847\times10^{-7}`

Thus part of this *local interior* failure is integration across known
source knots, not failure of the force-free Faraday identity. The
change in the panel's degree-1–34 toroidal self-work matrix, relative
to its native value, is 4.2 parts per million for the old total field
but **4.66%** for the field change. The latter is measured by forming
the change in current before taking its quadratic energy. This is
neither an estimate of the full magnetic energy error nor a corrected
Faraday voltage. The physical closed circuits traverse this panel
below their apex supports; their flux is tested separately below.

**Integrate both current components on the same radial rule.** With
six nodes per knot interval the same zero-work residual is
:math:`1.206\times10^{-5}` on the 193-current rate and
:math:`2.145\times10^{-7}` on its difference from 184. With twelve
nodes per interval it falls to :math:`1.768\times10^{-8}` and
:math:`1.479\times10^{-8}`, respectively. As a control, freshly
evaluating the horizontal current on its *original* nodes at the latter
setting gives :math:`3.414\times10^{-6}` and :math:`2.847\times10^{-7}`,
essentially the result in the last row of the table. The improvement
requires integrating both physical components consistently; it was
not obtained by altering either the sources or the boundary law.

:download:`Signed boundary, Green and source work, including the radial
densities and 22 panel tests <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-ideal-boundary-volume-work-by-panel.npz>`;
:download:`replay and independent radial refinement driver
<../validation/igrf_interface_transmission_2026-10-24/ideal_boundary_work.py>`.
The four physical quadrature records are
:download:`native nine <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-ideal-boundary-volume-work-by-panel-4-whole-q9.npz>`,
:download:`unsplit twelve <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-ideal-boundary-volume-work-by-panel-4-whole-q12.npz>`,
:download:`split six <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-ideal-boundary-volume-work-by-panel-4-split-q6.npz>`,
and :download:`split twelve <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-ideal-boundary-volume-work-by-panel-4-split-q12.npz>`.
The matched horizontal-current records are
:download:`six <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-ideal-boundary-volume-work-by-panel-4-split-q6-P-matched.npz>`,
:download:`twelve <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-ideal-boundary-volume-work-by-panel-4-split-q12-P-matched.npz>`,
and the :download:`native horizontal-current control <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-ideal-boundary-volume-work-by-panel-4-split-q12-P-native-control.npz>`.

**Does this panel explain the actual 304-current circuit voltages?**
Keep the fixed-drive 202- and 304-current rates, including the sheets.
Resample the complete radial current in geographic harmonics through
degree 208. Measure just this panel's toroidal flux through the actual
250 km footprints. Splitting at the three knots changes the 304-current
voltage by **0.190 mV RMS** on the matched sites and **0.233 mV RMS**
on the two other rings: **0.212 mV RMS** over all 32, at most 0.453 mV.
Six to twelve points per knot interval then changes it by **0.000066 mV
RMS** over all 32. This is small beside the **8.35 mV RMS** discrepancy
on the very same rate. It is the change in a measured toroidal
*contribution*, not a re-solve, a whole-gap error bound or a test of the
poloidal observation. Do not transfer the 184-to-193 work percentage
above to this different pair of rates.

The :download:`panel driver <../validation/igrf_interface_transmission_2026-10-24/switch_panel_currents.py>`
keeps the complete radial rule and the selected shell indices in each
record. Signed, degree-resolved fluxes are available for the sixteen
matched sites
(:download:`native <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-switch-current-panel-4-native9-footprints-q32.npz>`,
:download:`split six <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-switch-current-panel-4-split6-footprints-q32.npz>`,
:download:`split twelve <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-switch-current-panel-4-split12-footprints-q32.npz>`)
and the two original rings
(:download:`native <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-switch-current-panel-4-native9-other-rings-q32.npz>`,
:download:`split six <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-switch-current-panel-4-split6-other-rings-q32.npz>`,
:download:`split twelve <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-switch-current-panel-4-split12-other-rings-q32.npz>`).

**Can the work error on this panel select the wrong current amplitudes?**
Reconstruct the native toroidal field of the parent and the change
to the 304-current rate. Integrate its work against *every* original
FAC and sheet test, then restrict those equations to the solved space.
Repeat on the four knot intervals. For :math:`H(t)=H+t\,\Delta T`,
the sensitivity :math:`x'(0)=-H^{-1}\Delta T\,x(0)` changes the native
32-site voltage by **0.634 mV RMS** at six nodes per interval and
**0.637 mV RMS** at twelve. This derivative is not the solution at
:math:`t=1`.

We can bound that solution without assuming the derivative is exact.
Reintegrate the magnetic work on the predicted corrections as physical
currents; this gives the changed operator's exact action on a small
subspace. Use the original load to make the trial stationary on that
subspace. If :math:`r` is the remaining loaded residual and :math:`z`
the unknown correction, then

.. math::

   z^T P z \le z^T H(1)z = -z^T r, \qquad (H(1)K)^T z=0 .

Here :math:`K` consists only of measured current variations; :math:`P`
is the unchanged positive poloidal work. The inequality follows because
every remaining toroidal shell contributes nonnegative magnetic energy.
The resulting ellipsoid contains the exact re-solve for this **finite
panel replacement**. Its RMS voltage on the fixed native 32-site
observer lies between **8.55 and 9.30 mV** for 202 currents and
**8.118 and 9.018 mV** for 304 (bounds rounded outwards). Even
dropping the orthogonality condition and using only the positive
poloidal energy gives **8.11–9.09 mV RMS** for 304. The conclusion
does not depend on resolving a narrow numerical null space.
The original 304 voltage reconstructed
from the linear observation rows agrees with the independent physical
evaluation to 0.00095 mV RMS. Circuit rows are used only after solving
or enclosing the work equations. This excludes the identified panel's
toroidal work as the sole explanation on that observer; it is not a
bound on changing the work over the whole gap or jointly changing
the observing operator.

:download:`Signed flux, every retained work equation and both split-order
sensitivities <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-switch-panel-4-circuit-and-work-balance.npz>`;
:download:`corrected trial rates, residuals and joint voltage bounds
<../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-switch-panel-4-exact-work-voltage-enclosure.npz>`.

.. _igrf-whole-gap-radial-control:

Which radial errors reach a finite footprint?
---------------------------------------------

Keep the drive, 304 physical current patterns, boundary laws, angular
magnetic mesh and 32 held-out 250 km circuits fixed. Integrate on 58
intervals bounded by the union of the Green panels and the physical
FAC knots. This changes numerical integration, not the model or the
number of free amplitudes.

**Toroidal work.** At 352 radial nodes reconstruct the combined fields
of the 202-current rate and the change to the 304-current rate.
Self and mutual source work agree with the independent volume energy
to :math:`2.1\times10^{-14}`; testing the fields on all original FACs
and sheets and transforming back gives agreement to
:math:`2.5\times10^{-11}`. Both errors are normalized by the geometric
mean of the two relevant self energies. The work changes by at most
:math:`4.2\times10^{-5}` under the same normalization. That small number
does **not** bound the change in circuit voltage.

On the unchanged observer the derivative
:math:`-R H^{-1}\Delta T x` is **12.32 and 12.49 mV RMS** at 202 and
304 currents, respectively. At 304 its spatial correlation in the
sense of a normalized dot product with the original voltage is +0.258.
The derivative of the RMS error itself is therefore **+3.22 mV** per
unit of the interpolation parameter: it initially increases. Neither
derivative gives the error at the final parameter. Re-solving within the two
measured current directions gives **8.32 mV RMS**, versus **8.35 mV**
initially. The rigorous bound from unchanged poloidal energy alone
still contains zero and extends above 21 V; it is **uninformative**
for the unrestricted 304-current re-solve. Do not substitute either
the derivative or the two-direction solve for that result.
:download:`Whole-gap work, retained equations, sensitivities and bounds
<../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-switch-whole-gap-common-radial-q6-retained-equations.npz>`.

The sensitivity is not created by the last 102 FAC patterns. To test
that distinction, hold the *same* forcing :math:`f=\Delta T x_{304}`
fixed and solve :math:`H_n d_n=-f_{1:n}` in each nested native space.
The ratio :math:`(-d_{202}^T f_{1:202})/(-d_{304}^T f)` is **0.99618**:
the parent space already contains 99.62% of the squared native
magnetic norm of the correction. Its voltage derivative has 12.32 mV
RMS, versus 12.49 mV for 304. This is an energy projection, not
sitewise agreement: the RMS of the signed difference between these two
voltage patterns is still **4.80 mV**.

**Finite toroidal correction.** Add the two magnetic response directions
to the two original rate directions, recompute their fields on all
352 shells, then re-solve in that four-dimensional space. No circuit
voltage enters the rate calculation. At 304 currents, the residual on
*all* current equations drops from :math:`6.62\times10^{-4}` to
:math:`7.42\times10^{-6}` of the load in the native dual energy norm.
Nevertheless the held-out discrepancy increases from **8.35 mV** to
**16.45 mV RMS** with the original observer or **16.58 mV RMS** when
the toroidal flux is measured afresh. Changing just the observation on
the original currents changes the signed site voltages by **0.249 mV
RMS**. The readjustment of the currents, not retracing the observation,
accounts for most of the change in this calculation.

Can the remaining current amplitudes remove the error? For each
disjoint shell group let :math:`T_i` be its positive toroidal work,
:math:`K` the measured rates, :math:`B_i=T_iK`, and
:math:`G_i=K^T T_iK`. Orthogonal projection of any magnetic field
onto these measured fields gives the energy inequality

.. math::

   H_{\rm new} \succeq P + \sum_i B_i G_i^{-1} B_i^T .

Use this lower bound only to enclose the unknown exact solution, not
as a substitute for its work matrix. The resulting voltage ellipsoid
has a centre and a maximum excursion in each direction. On the 304-current
space, a stored unit combination of the 32 circuits has centre **13.044**
and maximum excursion **8.592 mV** after division by :math:`\sqrt{32}`.
It therefore excludes zero. The first and second sets of 16 circuits
carry 47.7% and 52.3% of the squared witness weights, respectively;
no individual circuit carries more than 26.4%. The outward-rounded RMS intervals are
**4.60–68.84 mV** at 202 currents and **4.45–78.16 mV** at 304.
The lower bound applies to **all** currents, not only the four re-solved
directions, but only on the *original* observer, with the *original*
poloidal work and the specified discrete toroidal rule. It does not
bound the jointly changed observer, other magnetic meshes, or a time
trajectory. The choice of a circuit combination certifies an error
after the solve; it never defines a forcing or fitted current.
:download:`Finite re-solve, shell energy bound, circuit witnesses and
independent observations <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-switch-whole-gap-common-radial-q6-finite-correction-and-ribbons-shell-bound.npz>`.

**Independently remeasured toroidal flux.** By reciprocity of the
shell Poisson solve, impose two signed combinations of the original
ribbon loads, then pair their fields with *every* current. Across the
four independently observed rate directions, direct and reciprocal
voltages differ by at most **0.0283 microvolts** after dividing by
:math:`\sqrt{32}`. Apply these new observing rows to the same energy
enclosure. The resulting lower bounds on 32-site RMS are **4.71638
mV** at 202 currents and **4.56579 mV** at 304. The original
observer gives 4.60173 and 4.45286 mV by the same calculation.
As a conditioning check, change to coordinates in which the original
magnetic work is the identity and impose orthogonality to the measured
actions with Lagrange multipliers instead of an explicit null space.
At 304 currents the energy bound's condition number changes from
:math:`3.27\times10^8` (diagonal scaling) to 310. Both signed lower
bounds agree with the original calculation to within
:math:`4\times10^{-14}` V RMS. This checks the evaluation of the
inequality, not the physical adequacy of either field space.
Thus, even allowing every retained current to respond, correcting
both toroidal work and its measurement cannot close the circuits.
The **poloidal work and observation are unchanged** in this control;
it makes no claim about an unrestricted solve with changed poloidal
work. See the :download:`full-current bounds, signed witness intervals
and independent replay errors <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-switch-whole-gap-common-radial-q6-reciprocal-witness-full-current-bound.npz>`.

Replace the poloidal observing rows as well, using the adjoint of the
radial Green flux on the repaired source rule. On the two base fields
this agrees with directly tracing the perimeters to **0.0090
microvolts** per RMS site. The lower bounds with **both** observations
remeasured are **4.79994 mV** at 202 and **4.65797 mV** at 304.
The stationary magnetic problem for these bounds still uses the
*original poloidal work*. Changing a flux measurement does not
change a current equation. :download:`Both observers, independent
replay and full-current bounds <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-switch-whole-gap-common-radial-q6-reciprocal-witness-both-observers-all-currents.npz>`.

**Poloidal field.** Re-evaluate the physical horizontal current on the
original and split radial nodes. Independently reconstruct
:math:`B_r=\ell(\ell+1)S/r^2` on the traced ribbon perimeters, from
:math:`-S''+\ell(\ell+1)S/r^2=-rj_{\rm DF}`, with zero normal field
on both spheres for this current contribution. The source and perimeter
integrations use different nodes. The manufactured field
:math:`S=r^3(r-a)(R-r)` tests the sign, normalization, endpoints and
reversal of a circuit without using a magnetic work matrix.

For the **lowest 95.5 km of source support only**, the original
20-node interval and the split 8+6-node rule give contributions of
27.52 and 28.18 mV RMS at 304 currents. The RMS of their *signed
sitewise difference* is **1.40 mV** (maximum **3.99 mV**). The
contribution decomposes linearly by source radius; this is not the
total gap flux or an error attributed to a point close to a knot.
The two tests above probe different effects and should not be added.
:download:`Original interval and physical perimeters
<../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-switch-native-radial-P96-lowest-parent-panel-traced-circuits.npz>`;
:download:`split interval on the same currents and perimeters
<../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-switch-whole-gap-common-radial-q6-P96-lowest-parent-panel-traced-circuits.npz>`.

Which rule is responsible? Increase only the order on the same two
subintervals. At fixed 304-current rate the comparison to the 18+18
result is:

.. list-table::
   :header-rows: 1

   * - Source quadrature
     - Signed site differences, RMS (mV)
     - Relative magnetic norm of the difference field
   * - Original unsplit 20
     - 0.000182
     - Not measured on the same split polynomial basis
   * - Split 8+6
     - 1.39947
     - 38.45%
   * - Split 12+12
     - 0.000965
     - 2.03%

The coarse split **degrades** this contribution. The agreement of the
circuit estimates does not imply comparable accuracy of the local source's
field in magnetic norm. For that norm, lift each bounded source
polynomial :math:`xj_{\rm DF}` to the finest nodes on the same
subinterval, subtract the current densities, and reconstruct the
difference field *before* squaring. Set those sources to zero outside
the selected intervals, but integrate their magnetic energy throughout
the physical gap; the top of the selected region is not a boundary.
The independent source and volume work matrices agree to
:math:`3.7\times10^{-13}` after normalization by the respective self
energies. Of the squared 12-to-18 difference, **77.5% lies at harmonic
degrees 1–8** (median degree 4). As a scale comparison, its field norm
is 2.03% of the field generated by the local source, but only **0.0773%**
of the entire native 304-current poloidal norm (**0.0131%** of the
native poloidal-plus-toroidal norm). These last two ratios normalize a
field difference; they are not changes in total energy, which also
requires the cross terms with the rest of the gap.
See the :download:`12+12 traced voltages <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-switch-whole-gap-common-radial-q12-P96-lowest-parent-panel-traced-circuits.npz>`,
:download:`18+18 traced voltages <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-switch-whole-gap-common-radial-q18-P96-lowest-parent-panel-traced-circuits.npz>` and
:download:`difference-field work and volume energies <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-switch-whole-gap-common-radial-q6-P96-lowest-parent-panel-field-convergence.npz>`.

A fourth rule tests the choice of reference. Going from 18+18 to
24+24 changes the signed ribbon voltages by **0.825 nV RMS** (maximum
3.19 nV) and the magnetic norm by **0.00126%** of the 24+24 field.
The source/volume check on the full difference-field Gram is
:math:`4.8\times10^{-13}`. Thus this region is resolved at 18+18
on both specified observables to these measured differences. This
does not establish convergence of the other source regions or of a
current rate re-solved on a different work operator.
:download:`24+24 ribbon observation <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-switch-whole-gap-common-radial-q24-P96-lowest-parent-panel-traced-circuits.npz>`;
:download:`four-order source and volume energy comparison <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-switch-whole-gap-common-radial-q6-P96-lowest-parent-panel-field-convergence-through-q24.npz>`.

The remaining difference comes from the **lower 47.8 km of source
support**. At fixed orders 12 and 18, the lower half alone produces
0.000963 mV RMS of change on the ribbons; the upper half alone gives
0.00000567 mV. Their signed sum reproduces 0.000965 mV. In magnetic
work the upper half contributes only :math:`1.26\times10^{-6}` of
the squared difference norm and the interference term is negligible
at this precision. This locates the source of the difference, not the
spatial extent of its magnetic field. The largest pointwise current
interpolation discrepancy near the *upper* edge of the 95.5 km region
does not locate the dominant field error.
:download:`Lower-half field differences <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-switch-whole-gap-common-radial-q6-P96-lowest-parent-panel-field-convergence-lower-half.npz>`;
:download:`upper-half field differences <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-switch-whole-gap-common-radial-q6-P96-lowest-parent-panel-field-convergence-upper-half.npz>`.

**Whole-gap replay and finite rate test.** On the original radial rule,
the direct Green reconstruction changes the original poloidal circuit
contribution by **0.00682 mV RMS**, against a poloidal signal of
**4.256 V RMS**. Its complete poloidal energy on the 304-current rate
agrees with the previously assembled value to **0.086 parts per
million**. Independently pairing that rate with all 304 retained
current equations changes the original poloidal work vector by
**0.47 parts per million of the applied load** in the original
dual magnetic-energy norm. This tests an entire column action,
not the poloidal matrix on every possible rate. Re-solving the
original full 304-current matrix independently changes the 32-site
voltage by less than **2 nV RMS**. The separate toroidal contribution is
**4.254 V RMS** and largely cancels the poloidal one.

Keep the toroidal work on the common 352-node rule and use its freshly
integrated toroidal circuit flux throughout the following comparison.
For each poloidal rule, sum the **signed** poloidal and toroidal
fluxes at each of the same 32 sites. The second column of results
re-solves the two rate amplitudes using their full two-by-two
magnetic work before measuring those fluxes.

.. list-table::
   :header-rows: 1

   * - Poloidal source quadrature
     - Original 304-current rate (mV RMS)
     - Re-solved in the two measured directions (mV RMS)
   * - Original, 416 nodes
     - 8.496
     - 8.468
   * - Common, 352 nodes
     - 8.235
     - 8.227
   * - Common with the lowest two panels at order 18, 374 nodes
     - 8.566
     - 8.535

At fixed rate the coarse whole-gap poloidal energy differs from the
original by 344 parts per million; after the local repair this drops
to 0.040 parts per million. The repair changes the local source's own
work by :math:`-8.71327\times10^{-4}` and its mutual work with all
other sources by :math:`+4.86823\times10^{-6}` in the switch energy
units. Both source pairing and volume integration give the same net
change, :math:`-8.66459\times10^{-4}`. The signed change in the
whole-gap circuit voltage agrees with that generated by the changed
sources alone to :math:`2.5\times10^{-15}` V at every site.
The remaining repaired-versus-original poloidal voltage difference is
0.244 mV RMS, while the net Faraday discrepancy remains over 8 mV.
The smaller coarse-rule mismatch is not evidence of a better solution.
Nor is the repaired result set by one exceptional site. On the
two-direction re-solve, the eight matched apex-height circuits give
8.01 mV RMS, the eight matched apex-longitude circuits 7.88 mV,
and the two independent rings 8.45 and 9.68 mV. Of the 32 held-out
circuits, 26 exceed 1 mV in absolute value; the largest is 20.62 mV.

Could different amplitudes of these same two currents fix the result?
Keep only the parent work equation
:math:`H_{00}y_0+H_{01}y_1=-u_0` and allow **any** second amplitude.
If :math:`R_0,R_1` are the two directly measured 32-site voltage
vectors, every possible result is :math:`b+s y_1`, where
:math:`b=-R_0 u_0/H_{00}` and :math:`s=R_1-R_0H_{01}/H_{00}`.
The component of :math:`b` perpendicular to :math:`s` cannot change.
Its RMS is **8.519 mV** on the repaired field, versus **8.535 mV**
in the actual work solve. Even dropping the second equation cannot
close Faraday within these two directions. This is a bound on the
measured space, not on all 304 current amplitudes; no circuit voltage
was used to choose an amplitude in the magnetic solve.
See the :download:`whole-gap self and mutual work and voltage additivity
<../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-switch-whole-gap-common-radial-q6-P96-lowest18-full-work-and-flux-change.npz>`
and :download:`repaired direct poloidal fluxes by source region
<../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-switch-whole-gap-common-radial-q6-P96-lowest18-traced-circuits.npz>`.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/closed-switch-field-cancellation-20261204.png
   :alt: Poloidal and sign-reversed toroidal voltages coincide on the volt scale. On the millivolt scale their signed sum ranges from about minus 18 to plus 21 across the four groups of circuits.

   Each column is the **same circuit on the same re-solved rate** in
   both panels. The top reverses the toroidal sign for comparison;
   the bottom adds the signed contributions. Sites within each group
   are ordered by apex longitude. Reproduce with ``circuit-components``
   in ``plot_poloidal_switch_convergence.py`` using the
   :download:`corrected work and circuit measurements <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-switch-whole-gap-common-radial-q6-P96-lowest18-joint-rate-and-circuits.npz>`.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/lowest-source-radial-convergence-20261203.png
   :alt: The coarse rule changes individual ribbons by millivolts; the finer rule changes them by microvolts. Most of the difference-field energy is at low spherical harmonic degrees.

   The same 32 circuits are measured at fixed current. Note the
   different voltage units on the two left axes. Each curve on the
   right is normalized by its own total energy; it shows *where* in
   degree the energy lies, not that the three fields are equally large.

The remaining distinction is between **readjusting currents within
the 304 retained patterns** and **releasing omitted physical currents**.
At the original 304-current rate, the coarse-to-native change in
poloidal work against all 304 rows was 296 parts per million of the
applied load; the repaired-to-native change is 0.899 parts per million.
The toroidal change is 662 parts per million in the same norm. Using
the independently measured current rows recovers 8.53520 mV RMS for
the two-direction solution, also obtained directly from field energies.
To go beyond it, pair the field with every original current
equation, not just the two used in the solve. The unbalanced
work selects three changes: one in the retained patterns, one from
smooth closed FACs, and one from the remaining original currents
and sheets. The old magnetic inverse selects directions only. Each
new field needs its own magnetic energy, its mutual work with the
other fields, and its independently measured circuit flux before
re-solving with the same boundary load. No held-out voltage selects
the directions or their amplitudes. All three changes have negative
first variation of the magnetic quadratic on the two-direction solution.
This establishes that they can improve stationarity, not that they
improve Faraday. See the :download:`current changes and measured first
variations <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-switch-whole-gap-common-radial-q6-P96-lowest18-joint-search-mixtures.npz>`.

Two independently integrated combinations of the 32 circuit voltages
give a check before computing the new self-energies. Keep both base
work equations and release one current at a time. Write the additional
amplitude as :math:`z`: its magnetic equation is :math:`h z=-g`,
with :math:`h>0` (energy after eliminating the base) and :math:`g<0`
(measured first variation). Thus :math:`z>0`. For the response inside
the retained space, the amplitude closest to zero voltage in the two
observed combinations is instead :math:`-0.731`. Even allowing any
positive self-energy, this **single correction** leaves at least
6.833 mV RMS across the 32 circuits. The respective bounds for the
smooth closed and remaining original responses added separately are
2.968 and 5.956 mV. These are not bounds on their joint solve: mutual
work changes the amplitudes. See the :download:`signed circuit
predictions <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-switch-whole-gap-common-radial-q6-P96-lowest18-joint-search-independent-circuit-prediction.npz>`.

.. _igrf-five-field-radial-work:

**What happened when all five fields were re-solved?** The
:download:`measured magnetic work, solved rates and held-out voltages
<../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-switch-whole-gap-common-radial-q6-P96-lowest18-joint-search-solve.npz>` give 8.535 mV RMS for the base,
16.612 mV after releasing a change inside the retained currents, and
9.159 mV after also releasing the smooth closed FACs and the remaining
original FAC/sheet response. All self and mutual work is included.
Seventeen of 32 sites improved, but the largest absolute residual
increased from 20.62 to 22.72 mV. A different control uses the
:download:`original 5,845-current solution with corrected circuit observations
<../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-switch-whole-gap-common-radial-q6-P96-lowest18-joint-search-original-currents-corrected-observer.npz>`: two independent circuit combinations give
a lower bound of 6.53 mV RMS on that solution. It does not solve the
new work equations or include the 15 added FACs.

**Which part of the older magnetic work was wrong?** Undo the base-field
admixtures to isolate two currents already present in the original model.
Use the same physical current samples, spherical harmonic degree 96 and
zero-normal magnetic boundaries in every row below. Change only the radial
trial for the poloidal field. These percentages compare energy at *fixed
current*. For the last column, *re-solve* all five amplitudes with that
trial's work, keep the toroidal work and drive fixed, and apply the same
independent Green-field observer.

====================  ==================  ===================  =====================
Radial field          Smooth closed FAC   Other FACs / sheets  32-circuit RMS (mV)
====================  ==================  ===================  =====================
14 spline panels       9.01%               15.02%               9.91
28 spline panels      61.71%               33.67%              10.63
56 spline panels      95.78%               56.64%               7.56
112 spline panels     99.985%              66.22%               7.66
Radial Green field    100%                 100%                 9.16
====================  ==================  ===================  =====================

On the smooth current the 14-panel field reproduces the old poloidal
work to 0.27 parts per million despite the independently sampled source.
The Green field gives **11.10 times** that poloidal work; the toroidal
work changes by only **0.066%**. Thus the old radial *field space*, not
the integration of this current into it, explains the missing poloidal
work on that source. The result is not universal: the 14-panel replay
is 3.46% below the old poloidal work on the other current, and even
112 panels miss a third of its Green-field energy. The Green calculation
uses the radial Dirichlet solution directly; it does not require 112
spline panels. Neither the 7.56 mV finite-trial minimum nor the 9.16 mV
Green result establishes continuum convergence in the other discretizations.
The :download:`degree-resolved work, nested re-solves and two-equation
voltage bounds <../validation/igrf_interface_transmission_2026-10-24/closed-switch-fixed-FAC-radial-work-20261204.npz>` include all signed cross terms.
Reproduce this comparison with ``current_krylov.py switch_radial_work``
and ``--refinements 1 2 4 8``.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/closed-switch-fixed-FAC-radial-work-20261204.png
   :alt: The smooth FAC loses most energy at high degree. The five-current circuit residual remains above seven millivolts at every radial resolution shown.

   Half the missing work is below or at degree 70 for the smooth FAC,
   but below or at degree 13 for the remaining FAC/sheet source. Each
   curve is normalized separately. On the right, the squares give
   the smallest circuit RMS compatible with the two base equations
   anywhere in the five-field space, not the result of the physical
   five-equation solve (circles). The Green field is not a further
   spline mesh.

**What if angular work and observation are refined together?** Re-solve
the same five currents at each poloidal harmonic cutoff and measure
two independent signed combinations of the circuits with precisely the
same harmonics. The toroidal field, drive, FAC samples and footprints
stay fixed. On the radial Green field, the resulting **lower bounds**
for the 32-site RMS are 5.765, 6.991 and 7.747 mV at degrees 80, 88
and 96. In contrast, observing those three solved rates with the *fixed*
degree-96 field gives **actual** bank RMS values 8.828, 9.004 and
9.159 mV. The matched 88→96 change is 0.756 mV RMS in the two
projected combinations, expressed per 32 circuits. Thus angular
resolution still matters; the small change seen with a fixed observer
is not an angular convergence certificate. At 96 the separate
poloidal and toroidal fluxes are 4.257 and 4.254 V RMS. Their
9.159 mV signed remainder is about 0.22% of either component, not a
relative error against the required zero.
The :download:`crossed radial and angular study
<../validation/igrf_interface_transmission_2026-10-24/closed-switch-radial-and-angular-work-20261204.npz>`
preserves every cutoff through 96, including the observation-only
change at fixed rate. It does not refine the physical current space
or certify the omitted angular tail.

**Does the mismatch exist on smooth current equations too?** At
the same two-field rate, replace the first 16 physical test pairs by
their independently projected, charge-balanced FAC densities. Every
one receives exactly zero work from the upper gradient. Apply the
natural poloidal and toroidal current equations directly, including
the fields of the sheets. At 12 apex cells/longitude order 64 the
result is 6.223 mV RMS; at 24/80 it is 6.342 mV. The actual matched
circuits give 7.946 mV. Thus the reduced rate also fails admissible
smooth current tests. This is not a quantitative explanation of
every site: **physical minus projected**, calculated site by site,
is still 6.286 mV RMS at 24/80. In particular, the individual
poloidal/toroidal projection differences improve from 70.56/73.74
to 4.13/3.49 mV RMS, but their signed sum does not improve.
The :download:`matched fields and smooth test equations
<../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-switch-whole-gap-common-radial-q6-P96-lowest18-closed-test-equations-and-circuits.npz>`
retain both signed components and both test-density resolutions.

**What remains after testing all 5,860 current equations at the five-field
solution?** Across the original 5,845 rows the residual falls from 892 to
148 parts per million of the load in the original dual work norm. It is
not zero. On the 16 matched circuits the physical voltage is 8.164 mV RMS;
the 24/80 smooth current tests give 4.850 mV RMS. Their **signed sitewise
difference** is 6.277 mV RMS. That difference changes by only 0.203 mV RMS
between the two- and five-field solutions, although the physical circuit
voltages change by 3.094 mV RMS. The narrower correction confined to the
retained space illustrates the danger of an aggregate criterion: it
reduces the retained work residual from 661 to 7.42 parts per million,
yet the 32-circuit RMS rises from 8.535 to 16.612 mV.

There is a direct check without another field computation. With the two
base work equations satisfied, three independent differences between
the nested solutions span every allowed change in this five-field space.
On the 16 matched sites, minimizing the *smooth-test* voltage over those
changes gives 0.254 mV RMS, **but the physical circuits still give
6.225 mV RMS**. Minimizing the physical voltage instead cannot do better
than 5.010 mV RMS on those sites. Neither minimizer is a simulation.
These comparisons distinguish unresolved governing equations from
the difference between a projected test density and a physical circuit.
They do not identify the continuum value using one in place of the other.
Reproduce the first comparison using the :download:`all-equations check
on the actual five rates <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-switch-whole-gap-common-radial-q6-P96-lowest18-joint-search-all-equations.npz>`:

.. code-block:: python

   # Each column observes one re-solve at the same 16 sites.
   physical = check["matched_physical_V"].sum(axis=-1)
   smooth = check["projected_closed_test_V"][-1].sum(axis=-1)
   d_smooth = smooth[:, 1:4] - smooth[:, :1]
   d_physical = physical[:, 1:4] - physical[:, :1]
   amplitudes = np.linalg.lstsq(d_smooth, -smooth[:, 0], rcond=None)[0]
   rms_mV = 1000 * np.sqrt(np.mean((physical[:, 0] + d_physical @ amplitudes)**2))

**Does the test density itself converge on the corrected field?** Freeze
the final five-field rate and project the *same* physical pairs onto
24/80, 48/80 and 48/112 (apex cells / maximum longitude order). Do
not refit any current amplitude. On all 58 radial source intervals,
the physical-minus-projected **poloidal** voltage is 4.136, 4.170
and **0.0272 mV RMS** across the same 16 sites. At 48/112 the two
directions give 0.0308 (apex height) and 0.0230 mV (longitude).
The two directions alternate at each site in the geometry file.
At 24/80 the independently
accumulated signed voltages replay the original work rows to within
:math:`9\times10^{-14}` V at every site. Thus refining the test in
longitude removes almost all of this component's discrepancy on the
corrected field. It does not make the physical circuit voltage vanish.
The :download:`three charge-balanced test projections
<../validation/igrf_interface_transmission_2026-10-24/matched-closed-IGRF-frozen-five-20261204-test-sources.npz>`
and the ``refined-poloidal-work`` and ``--closed-test-work`` calculations
use one reported rate. Combine both components with
``refined-switch-balance``; it requires all poloidal intervals and
toroidal shells and checks the original perimeters and work again.

With all 352 toroidal samples included, summing the two signed components
before taking any RMS gives:

.. csv-table::
   :header: "Apex cells / longitude order", "Traced (mV RMS)", "Current test (mV RMS)", "Sitewise difference (mV RMS)"

   "24 / 80", 8.164, 4.850, 6.277
   "48 / 80", 8.164, 7.296, 6.256
   "48 / 112", 8.164, 8.087, 0.269

At 48/112 the discrepancies are 0.244 mV RMS for height separations,
0.292 mV for longitude separations, and at most 0.600 mV at any site.
The independently replayed direct toroidal voltages agree with the
archived ones within 35 nV; the replayed toroidal source and volume work
each agree with the solved work to relative error below
:math:`9\times10^{-14}`. These last numbers check the replay, not the
accuracy of Faraday's law. Refining the *test* recovers a nonzero
magnetic-work residual on the fixed rate; it does not converge the
*solution* or exclude a common error in magnetic reconstruction.
The separate poloidal and toroidal signals here are 2.916 and 2.914 V
RMS: their small signed remainder is why comparing either large
component alone, or subtracting their RMS values, is inadequate.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/matched-closed-IGRF-frozen-five-20261204-balanced-tests-signed.png
   :alt: The fine tests follow the signed traced voltages, not zero. The RMS difference falls to 0.269 millivolts while the physical signal stays at 8.164 millivolts.

   Same 16 held-out circuits, magnetic rate and boundary drive throughout.
   The two checks should agree with each other **and** give zero. Only
   the first requirement is approaching its target. The figure uses the
   :download:`complete signed component and replay results
   <../validation/igrf_interface_transmission_2026-10-24/matched-closed-IGRF-frozen-five-20261204-balanced-tests.npz>`.

For example, with that packet open as ``z``, all voltages are in volts:

.. code-block:: python

   traced = z["physical_V"].sum(axis=-1)       # 16 sites, P + T
   tested = z["projected_V"].sum(axis=-1)      # resolution, site
   error_mV = 1000 * np.sqrt(np.mean((tested - traced)**2, axis=1))

**Which part of the current test was missing?** The 48/80 and
48/112 tests have identical coefficients through longitude order 80.
On the fixed rate, orders 81–112 alone therefore contribute **6.070 mV
RMS**, and refining the apex cells at fixed order 80 contributes
4.611 mV RMS. These signed vectors cannot be added as RMS values.
Their components along the observed circuit pattern are respectively
3.138 and 1.836 mV, in addition to 3.109 mV from the original test.
Only 0.141 mV RMS of the added longitude-band work is accumulated
in the first 95.5 km above the ionosphere. This locates where the
*test current samples the field*; it does not locate the source of
a magnetic-field error. The :download:`signed radial and longitude
decomposition <../validation/igrf_interface_transmission_2026-10-24/matched-closed-IGRF-frozen-five-20261204-nested-test-bands.npz>`
retains both magnetic components in each radial interval.

**What if the magnetic field is under-resolved?** Keep the five
physical current patterns, toroidal field, boundary drive and 32 physical
circuits fixed. Truncate the *geographic poloidal field* in both the
magnetic work and the independent perimeter calculation, and re-solve
at every cutoff. Separately, change just the field observed on the
degree-96 rate, or observe each re-solve with the degree-96 perimeter.
These last two columns are diagnostics, not self-consistent solutions.

.. csv-table::
   :header: "Poloidal degree", "Re-solved and observed (mV RMS)", "Fixed rate (mV RMS)", "Fixed observer (mV RMS)"

   64, 9.544, 10.378, 8.387
   72, 7.768, 8.277, 8.621
   80, 7.647, 7.960, 8.828
   88, 8.338, 8.485, 9.004
   96, 9.159, 9.159, 9.159
   104, 9.778, 9.645, 9.282
   112, 10.437, 10.191, 9.381
   120, 10.816, 10.497, 9.448
   128, 11.007, 10.649, 9.490

The drop through degree 80 does not persist. From 88 to 96 the signed
voltages change by 2.437 mV RMS, larger than the change of their RMS
magnitudes. Referenced to the degree-96 solution, changing only the
observer gives a 2.351 mV RMS shift and changing only the rate gives
0.254 mV RMS. The mixed term is 0.00137 mV RMS. These are norms of
signed changes, not three numbers to sum. At degree 96, summing the
recomputed geographic degrees on the original paths reproduces the
previous voltages within :math:`10^{-13}` V. This checks the decomposition,
not convergence.
The :download:`per-cutoff work, rates and 32 signed circuit voltages
<../validation/igrf_interface_transmission_2026-10-24/fixed-five-IGRF-angular-field-20261204-through-96-solve.npz>`
use the same source samples at every cutoff. Longitude order in the
preceding test is a *field-line label*, not this geographic field degree.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/fixed-five-IGRF-angular-field-20261204-through-128-trial-and-field.png
   :alt: All five current spaces have their smallest sampled error around degree 80. The curves rise and begin to flatten towards degree 128, between 9.7 and 17.7 millivolts RMS, well above zero.

   Change both resolutions in a crossed study: solve each of the
   :download:`five current spaces at every magnetic cutoff shown
   <../validation/igrf_interface_transmission_2026-10-24/fixed-five-IGRF-angular-field-20261204-same-cutoff-solve-nested.npz>`.
   All 40 rates come from the work equations, not the circuits. The
   120-to-128 change in **signed site voltages** is 0.356–0.362 mV RMS
   across the five spaces. None is approaching zero over this range.

The additional degrees are measured on all 374 source radii and on
the same independent physical perimeters. The comparison keeps every
degree through 96 unchanged. As a control, :download:`recompute even the
shared degrees <../validation/igrf_interface_transmission_2026-10-24/fixed-five-IGRF-angular-field-20261204-same-cutoff-solve.npz>`:
the resulting degree-128 five-field voltages differ by only **71 nV RMS**.
From 96 to 128 the signed five-field readings move by **3.690 mV RMS**.
Changing just the field on the original rate gives 3.425 mV, changing
just the rate gives 0.536 mV, and the mixed term is 0.0035 mV. The
last two eight-degree increments change the signed readings by 0.737 and
0.362 mV RMS. These are measured increments, not bounds on the infinite
tail. The 13.17 mV bound for the complete 304-current problem at degree
96 must not be transferred to degree 128 without measuring its actions.

**Where does the field-cutoff change originate?** Unlike the test
support above, the :download:`field-source decomposition
<../validation/igrf_interface_transmission_2026-10-24/fixed-five-IGRF-angular-field-20261204-P96-source-regions.npz>`
groups the *currents generating* the field by shell and geographic
degree, then observes each contribution around the whole circuit.
For degrees 89–96 at the fixed rate, project each region's 32 signed
voltages along their sum. Of the 2.351 mV RMS change, 1.596 mV
comes from 1,146–2,517 km above the ionosphere and only 0.024 mV
from the lowest 95.5 km. This locates the observed *cutoff change*,
not the source of the entire 9.159 mV error.

One source-integration control uses the panel between 1.33507424
and 1.35006749 reference radii. In the five-field solution the
degree-96 poloidal voltage from this source region is 204.649 mV
RMS. Recomputing the common degrees in the degree-128 transform
changes the signed readings by 2.4 nV RMS; adding degrees 97–128
from the very same panel changes them by 0.199 mV RMS. Independently
increasing all source quadratures on this panel by 50% and 100%
changes the fixed-rate readings by 16.6 and 46.9 nV RMS. To allow
the currents to readjust, let :math:`D` denote the change in the
panel's source samples, :math:`G` the radial Green work operator,
and :math:`W=GJ` the original whole-gap field dual. The work change
is :math:`D^T W + W^T D + D^T G D`, including mutual terms with
sources outside the panel. The same two changes **after re-solving**
are 16.6 and 46.9 nV RMS. This rules out the tested panel's
source integration as an explanation on these circuits, not the
whole gap. Reproduce using ``switch-sources --source-refinement``,
the archived :download:`1.5× samples
<../validation/igrf_interface_transmission_2026-10-24/fixed-five-IGRF-angular-field-20261204-middle-panel-34-q1p5-source.npz>`
and :download:`2× samples
<../validation/igrf_interface_transmission_2026-10-24/fixed-five-IGRF-angular-field-20261204-middle-panel-34-q2-source.npz>`,
and ``poloidal_ribbon_flux --bounds`` with the exact panel edges.

Once poloidal work changes, the old poloidal matrix is *not* a
certified energy lower bound for the new 304-current problem.

One can bound the new toroidal energy without assuming that old
matrix is accurate. On each shell let :math:`M` be the weighted
two-component surface gradient metric, and :math:`D` the diagonal
of its longitude average on each meridional ring. The largest
eigenvalue of :math:`D^{-1/2}MD^{-1/2}` around that ring gives
:math:`c` such that :math:`M\preceq cD`. The gauge-fixed inverse
inequality reverses: the separable metric gives a **lower bound**
on the energy for every combination of the very same FAC and sheet
loads. It does not replace the physical Poisson solve. On one shell
at 1.04503 Earth radii the :download:`304-current bound
<../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-switch-whole-gap-common-radial-q6-P96-lowest18-all304-shell-metric-floor-s024-025.npz>`
is positive definite, and is 68.84–75.47% of the independently
:download:`measured shell energy <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-switch-whole-gap-common-radial-q6-P96-lowest18-five-fields-exact-shell-s024-025.npz>`
on all mixtures of the two base fields. This is a shell check,
not a whole-gap bound large enough to settle the switch by itself.

Using separate :download:`lower bounds on the corrected 304-current
work <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-switch-whole-gap-common-radial-q6-P96-lowest18-joint-search-repaired-work-all304-17-shell-bound.npz>` from 17 metric shells and projections onto all
five measured fields on 232 disjoint shells initially gave a **zero
voltage lower bound**. That check used only the base fields: it admitted
zero but did not predict it. The additional measured actions below
resolve the uncertainty without using the old poloidal matrix.

The next forward field is fixed by the unbalanced current equations
alone. It is the negative work residual in the original energy
coordinates, with all three existing amplitudes free to readjust.
All four belong to the retained 304-current space; two directions
in the separate five-field experiment go outside that space.
Even before measuring its self-work, positivity bounds its amplitude;
the independently measured circuit rows then imply at least **12.83 mV
RMS for this four-field step**. This lower bound is not a prediction
of the unrestricted 304-current solution. Two additional magnetic
fields test how much the remaining equations could change signed
voltages; they are never included in the forward solve. See the
:download:`source directions, descent, and amplitude bound
<../validation/igrf_interface_transmission_2026-10-24/retained-IGRF-physical-and-dual-20261204-sources.npz>`.
The check can use their measured magnetic energy without counting
it twice. If :math:`K\preceq H` is the existing work lower bound,
the extra information is the projection of the *remaining* positive
form :math:`H-K` onto the measured directions, not a second copy
of their full work. This changes only the uncertainty bound.

**How far does the physical correction actually move the circuits?**
All 352 toroidal shells and all 374 poloidal source radii enter this
answer. Let :math:`H_3` be the original three-field work,
:math:`g` its mutual work with the new current, and :math:`h` the
new current's self-work. Eliminating the first three amplitudes
gives the curvature :math:`h-g^T H_3^{-1}g = 1.024085` in the
chosen normalized coordinates. Computing it from the new field's
source or volume work agrees to relative error :math:`1.1\times10^{-15}`.
The work equations select amplitude :math:`6.7764\times10^{-5}`.
The independently traced voltages move by **0.135 mV RMS** sitewise;
24 of 32 sites improve. The total RMS changes only from **16.612
to 16.545 mV**. This is the three-to-four-field step *within the
retained currents*, not the separate five-field result above.

At fixed base equations the 32 voltage readings depend affinely on
this one amplitude. Even removing its work equation and choosing the
amplitude that best fits the voltages leaves **14.432 mV RMS**.
The minimizing amplitude would be 61 times the physical one. Within
the earlier positive-work amplitude bound the minimum is 16.051 mV.
Thus the failure of this direction is not a matter of a step that
was slightly too short. This argument does not constrain independent
directions outside the four-field space.

**Can the other 300 amplitudes repair the switch?** Not at this
field rule. Adding the fourth field reduces the retained work residual
from 7.42 to **0.0766 parts per million**. Independent actions measured
against the current equations reproduce the mutual work to
:math:`3.0\times10^{-10}` in normalized work coordinates. The direct
and reciprocal signed forward voltages agree within 0.20 μV. Using
the two diagnostic adjoints gives a :download:`lower bound above
13.17 mV RMS on all 304 currents
<../validation/igrf_interface_transmission_2026-10-24/retained-IGRF-physical-and-dual-20261204-voltage-check.npz>`.
It is a bound for this discrete magnetic problem, not an estimate
extrapolated to infinite field degree.

There is a shorter independent proof. Let :math:`H x_*=-u` be the
complete retained system, :math:`r=Hx+u` the trial residual, and
:math:`O` the two normalized signed circuit rows. For any measured
trial fields :math:`S` with actions :math:`B=HS`, and any weights
:math:`Y`, the exact identity is

.. math::

   O x_* = O x - Y^T S^T r - (O-Y^TB^T)H^{-1}r .

For positive :math:`K\preceq H`, Cauchy–Schwarz bounds the last term
in any site direction by the product of the primal and adjoint
residual norms in :math:`K^{-1}`. Least squares chooses :math:`Y`
only to tighten this error bound; it never sets a forward current.
Taking :math:`K` from **one toroidal shell at 1.04503 reference radii**
gives signed combinations of −71.751 and −20.158 mV, with at most
0.053 mV uncertainty in any unit combination of those two rows.
The two rows are orthonormal combinations of the 32 sites; dividing
their vector-norm lower bound by :math:`\sqrt{32}` gives **more than
13.16 mV RMS**. See the :download:`one-shell error certificate
<../validation/igrf_interface_transmission_2026-10-24/retained-IGRF-physical-and-dual-20261204-single-shell-dual-check.npz>`.
Only the error bound uses one shell. The physical load, field, work
and traced circuits still use the entire gap.

**Reproducing the separation.** In ``poloidal_current_spectrum.py``,
``switch-sources`` samples the fixed physical currents on a named
radial rule; ``region-order-work`` compares fields on a chosen
interval. In ``closed_ribbon_survey.py``, prepare the paths once with
``poloidal_perimeter_geometry``, then use ``poloidal_ribbon_flux``
on each set of source samples. Omit ``--bounds`` for the whole gap:
the observer rejects incomplete coverage and retains signed contributions
from the original radial intervals. For the complete poloidal work use
``switch-field``, ``tail-actions`` and ``sector-poloidal-work``; they
reconstruct the combined field before testing it against the physical
currents. To carry a local repair into that full field,
``refine-switch-samples`` replaces only the two measured panels
(374 total samples instead of 352); all other currents and
quadrature weights are unchanged. ``poloidal_region_balance``
checks that the change in whole-gap circuit voltage equals the change
from those panels, and separates the change in their own work from
their mutual work with the other sources. Neither check fits a voltage.
In ``current_krylov.py``, ``prepare_joint_switch`` takes the measured
poloidal and toroidal work against all current equations;
``solve_joint_switch`` takes the fields and traced fluxes of the
selected changes and compares the nested solves.
The figure can be reproduced with
``plot_poloidal_switch_convergence.py radial-orders`` from the linked
work and voltage packets.

.. _igrf-common-field-switch:

One field for all currents: the controlled switch
-------------------------------------------------

Two questions are distinct. Does each physical current generate the right
magnetic field? Do the boundary conditions select the right combination of
those currents? To separate them, first freeze the previous current rates.
Then re-solve the same boundary load in each of two current spaces (27 or
30 patterns), with each of two meridional field spaces (48 or 96 intervals).
The three additional patterns are closed, charge-balanced FACs selected
from the previously measured current-equation defect, not from a circuit
voltage. Each follows its traced IGRF legs, does no direct work against
the imposed upper gradient, and has a magnetic field at both boundaries.

At each of 191 radial work nodes, solve the surface Poisson equation for
the **sum** of volume and separating-sheet sources in each current pattern.
Use the full Fourier order 140 for every pattern, not only for the compact
currents. Pair the resulting field both with all current tests and directly
with the other field gradients. Likewise compute the poloidal Green field
from the summed current on 416 source nodes: its source and volume energy
matrices, including mutual terms, agree to :math:`7.0\times10^{-16}`
relative Frobenius norm. This checks assembly, not Faraday.

On the same frozen rates, the geographic Ampère observer compares
magnetic circulation with signed volume plus sheet current on finite
patches at 1.12, 1.27 and 1.45 Earth radii. The worst closed-patch
discrepancy falls from **41.69% to 5.84%** at fixed Fourier order
140 and fixed quadrature. Crossing-patch errors fall from **0.290%
to 0.019%**; upper-connected patch errors from **1.68% to 0.0067%**.
Each percentage uses the largest absolute enclosed current of its own
patch class. A separate 128-interval, order-96 observer gives **1.15%**
on closed patches. It is not a higher longitude-order solve.

The independent Faraday observer is prepared *before* using the new
rates. It returns signed poloidal and toroidal voltages on a represented
250 km control and held-out 100 and 500 km circuits. At 100 km it varies
both observation cutoffs, with the original drive, the frozen diagnostic
drive, and the maximum over the span of the three prescribed drives
reported separately.
For example, on the previous fixed drive the P208/T384 terms are
**+3.29933 and −3.28000 V**. Their **+19.33 mV** sum tests a zero
voltage, not the size of either field in isolation.

The 96-interval, order-140 **re-solves** give the following results.
On the original fixed drive, adding the three closed FACs changes the
100 km residual at P208/T384 from **+26.507 to −168.130 mV**; the
500 km residual at P208/T208 changes from **+2.096 to +511.052 mV**.
The 250 km control is already a current in the original 5,845-current
space, but is not a free coordinate of the 30-pattern reduction. Its
measured voltage becomes **−92.304 mV**, versus **−91.780 mV** on its
native perimeter. Do not attribute that discrepancy from zero to the
short-wavelength tail of the 100 km observer.

Block elimination in this *same* magnetic work matrix explains the
signs. At 100 km the newly freed FACs contribute **+340.710 mV**
and the induced change in retained currents contributes **−535.346 mV**.
At 500 km the contributions are **+468.680 and +40.276 mV**: they
reinforce one another. The source- and volume-integrated magnetic
work matrices agree to :math:`3.8\times10^{-14}` relative, and changing
between them in the solve alters no measured geographic voltage by
more than :math:`5.2\times10^{-8}` mV over the tested coordinates and
individual drives. The projected work on the fixed drive changes by
only **0.00113%** on adding the FACs. Neither agreement is a voltage
convergence test. The new FAC magnetic fields retain 75–90% of their
energy after orthogonal projection against the 27 retained patterns
(extreme generalized eigenvalues); the large change does not require
near-dependent magnetic coordinates.

.. csv-table:: Crossed re-solves: independent signed voltage on the original fixed drive (mV)
   :header: "Current patterns", "Field intervals", "100 km (P208/T384)", "500 km (P208/T208)", "250 km control (P208/T208)"

   27, 48, +19.391, +0.291, −0.405
   30, 48, −175.135, +516.875, −96.138
   27, 96, +26.507, +2.096, −0.354
   30, 96, −168.130, +511.052, −92.304

On the 100 km footprint, the FAC enrichment changes the voltage by
**−194.526 and −194.636 mV** on the two fields. The meridional change
alone gives **+7.115 and +7.005 mV** in the two current spaces.
Independently applying the field-change identity
:math:`H_1(x_1-x_0)=-(H_1-H_0)x_0` and the separate source-response
identity reproduces the measured voltage changes within **0.00009 mV**
over the 20 observations and three prescribed drives.

**Where the new discrepancy comes from.** Test all 5,845 original
currents and all six finer FACs individually. On the represented
250 km current, its own equation at 96 intervals gives **−91.783 mV**,
against **−91.780 mV** on its native perimeter. Hold each finer FAC
amplitude fixed in turn and eliminate the represented original-current
responses. On the fixed drive the remaining original-current defect in
that equation separates into **−0.498 mV** from the prescribed drive,
**+0.763 mV** from the first three FACs, and **−92.048 mV** from the
last three. The latter group accounts for **89.85%** of the squared
defect over all original currents in the old inverse-energy metric
(signed inner product with the total, including cross terms).
At 48 intervals its share is **99.40%**. This locates a failure of
the reduced current space; it does not imply failure of the continuous
mapping law.

This is not confined to the selected 250 km control. The five original
compact current pairs all have exactly zero applied gradient work. On
the 96-interval field their individual equation residuals on the same
drive change from **(+0.34, +3.64, −2.54, −8.52, +2.72) mV** to
**(−91.78, +286.10, −179.69, −606.47, +257.60) mV**. These are
independent current tests, not five geographic voltage measurements.

The targeted repair keeps the magnetic boundary problem unchanged.
If :math:`B` labels the retained original-current patterns and
:math:`Y` the finer FACs, the response of the old patterns at fixed
amplitude :math:`y` is
:math:`x_B=-H_{BB}^{-1}(U_B+H_{BY}y)`.
Apply **all** original test equations to this expression. Their
residual separates as :math:`r_0+\sum_j r_j y_j`: one set from the
upper drive, one from the magnetic field of each FAC. Use the old
inverse only to select original-current responses to these nine
independent loads; remove the part already spanned, integrate
their actual magnetic fields, and re-solve for *all* amplitudes.
As a diagnostic only, a single inverse update with the FACs held
fixed predicts a change of **−508.7 mV** on the 500 km circuit but
leaves **−67.7 mV** on the 100 km circuit. Neither is a re-solved
voltage. No circuit is used to select or scale a response.

**What the actual response solve changes.** On the 96-interval field,
integrate the nine additional original-current patterns, then re-solve
all 39 amplitudes. The conditional column below allows all nine
responses but holds the six finer FAC amplitudes at their previous
values. Only the last column is the new free solution. All entries
are independent geographic voltages on the same fixed drive, in mV;
the target is zero in each row.

.. csv-table::
   :header: "Circuit", "30 patterns", "FACs held (diagnostic)", "39 patterns, all free"

   100 km (P208/T384), −168.130, −28.892, −96.812
   500 km (P208/T208), +511.052, +77.812, +256.963
   250 km control (P208/T208), −92.304, −33.296, −110.231

The disagreement is not just a changed maximizing drive: on the
500 km loop the maximum over the three-dimensional drive space drops
from **1015.7 to 521.2 mV**, still far from zero. On the 100 km loop
the maximum drops from **514.8 to 141.4 mV**; raising the toroidal
observer order from 320 to 384 changes the free solution's fixed-drive
voltage from −98.47 to −96.81 mV. Two nearby cutoffs do not bound the
unmeasured tail. The native 250 km control gives **−108.81 mV**.

There is an exact way to separate the two feedbacks. Let the columns
of :math:`Z` give the minimum-energy current at each unit FAC
amplitude, allowing all represented original currents to respond with
no applied drive. For magnetic work :math:`H` and applied work
:math:`U`, the six FAC amplitudes satisfy
:math:`S y=-g`, where :math:`S=Z^T H Z` and :math:`g=Z^T U`.
Subscripts 0 and 1 denote the old and enlarged spaces. Then

.. math::

   S_1(y_1-y_0)=-(g_1-g_0)-(S_1-S_0)y_0 .

On the 500 km loop, readjusting the original currents at fixed FACs
changes the voltage by **−433.24 mV**. Releasing the FACs adds
**+2.49 mV** from the change in effective drive and **+176.66 mV**
from their changed magnetic work. At 100 km the corresponding changes
are **+139.24, +0.21 and −68.13 mV**; on the control they are
**+59.01, −1.32 and −75.62 mV**. The sum reproduces all independent
circuit changes to **0.00012 mV** over all tested rows and drives.
The six generalized energy ratios of :math:`S_1` to :math:`S_0`
are **0.197, 0.323, 0.337, 0.997, 0.998 and 0.999**.
Three independent FAC combinations can therefore store substantially
less magnetic energy after the original currents adjust. This concerns
the finite current space, not a change of physical impedance or any
extra energy assigned to the exterior.

Holding exactly the same 39 source patterns fixed and re-solving
on **48 rather than 96** intervals gives **−89.02, +254.44 and
−107.38 mV** (100, 500 and 250 km). In the three-dimensional subspace
of the *first* FAC family, the fine-mesh energy ratios are
**0.9974–0.9987**; for the *newly added* three they are
**0.236–0.447**. The latter family's magnetic work is not yet
insensitive to the original-current approximation.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/bisected-apex-FAC-screening-field-control-20261126.png
   :alt: The two field resolutions give similar voltages at each current-space size. Readjustment at fixed FAC and the change in effective magnetic work have opposing signs on all three loops.

   Left: full re-solves at each current-space size, using the same
   drive and independent loops. Right: signed changes from the 30- to
   39-pattern solve on the 96-interval field. The drive term is small,
   not omitted. :download:`Voltage and work decomposition for both fields <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-FAC-screening-field-control-20261126.npz>`.

On these same free rates the worst closed-patch Ampère errors are
**50.54%, 8.10% and 2.23%** in the 48/140, 96/140 and 128/96 fields;
the 96/140 field is the one used in the solve. At that resolution the
crossing and upper-connected patch errors are **0.0174% and 0.0065%**.
Magnetic source and volume work agree on the nine new patterns
to :math:`5.0\times10^{-15}` (poloidal) and
:math:`1.6\times10^{-14}` (toroidal) in relative Frobenius norm.
The energy identity at the switch is not a trajectory energy balance.

**Individual equations, not just the projected solve.** On the free
39-pattern rates the five undriven compact currents now give
**(−108.81, −12.82, −74.14, −231.93, +70.91) mV** on the finer
mesh. Independently pairing the Green dual with the five current
distributions on their traced legs reproduces these five equations.
For the first current its equation gives **−108.815 mV**, its
native magnetic perimeter **−108.811 mV**, and the geographic
observer **−110.231 mV**. The observer cannot explain the common
discrepancy from zero.

On the same drive the norm of the residual on all 5,845 original
currents in the original inverse-energy metric drops from **0.312%
to 0.245%** of the forcing norm. The individual test on the control
nonetheless worsens. Its remaining **−108.815 mV** separates into
**−0.035 mV** from the upper drive, **−2.207 mV** from the first
three FACs and **−106.573 mV** from the new three. The latter group
accounts for **97.24%** of the squared original-current residual
on the finer mesh and **102.01%** on the coarser one; these are
signed shares including cross terms, so a share can exceed 100%.

**Does this explain a held-out loop?** For each geographic footprint,
take its previously prepared flux row on the original physical
currents. Transform this row to the compensated current coordinates
by the transpose of the current-coordinate change and express it in
magnetic work units. Solve with the previously factored original work
matrix to obtain the fixed adjoint approximation
:math:`z=M_{\rm old}^{-1}h`. Neither the 30- nor the 39-pattern
rates select :math:`z`. Pair it with the measured original-current
residual :math:`r_o`, converting the result back to mV. On the
96-interval field and the same fixed drive:

.. csv-table::
   :header: "Circuit", "Observed change (mV)", "Change in weighted current residual (mV)", "Remainder (mV)"

   100 km, +71.317, +73.742, −2.425
   500 km, −254.089, −253.474, −0.615
   250 km control, −17.927, −17.830, −0.096

The 48-interval results give remainders of **−3.49, −0.60 and
−0.25 mV**, respectively. As a separate check on the 100 km loop,
using its independently prepared native-field adjoint gives +73.824 mV
for the equation term on the finer mesh. This identifies what changed
on two measured solutions. The remainder is **not** an error bound or
the predicted voltage at exact equilibrium: the part of the footprint
outside this adjoint also acts on any further change in the currents.
Keep these same diagnostic rows for the next solve.

To test assembly sensitivity, rebuild the 39-pattern magnetic and
applied work from all 5,851 individual equations, re-solve using both
test/trial orientations and their symmetric average, and apply the
same geographic observer. Across the 20 observed cases the largest
change on the fixed drive is **0.013 mV or less** on either mesh.
That is a check of the measured assembly difference, not a bound on
unrepresented currents. Keep the six FACs and the field mesh fixed
while improving the original-current response. Do not initialize a
history from these rates or change the boundary load to force closure.

:download:`Re-solved currents and complete magnetic work <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-shared-six-FAC-K96-m140-switch-20261126-screening-switch.npz>`;
:download:`independent geographic voltages <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-shared-six-FAC-K96-m140-switch-20261126-screening-switch-Faraday.npz>`;
:download:`finite-area Ampère checks on those rates <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-shared-six-FAC-K96-m140-switch-20261126-screening-switch-Ampere.npz>`;
:download:`individual equations on the finer mesh <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-shared-six-FAC-K96-m140-switch-20261126-screening-switch-current-equations.npz>`;
:download:`same tests on the coarser mesh <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-shared-six-FAC-K48-m140-switch-20261126-fixed-fine-responses-switch-current-equations.npz>`.

**A prospective test of that explanation.** Retain all six physical
FACs and the same 96-interval magnetic field. From the 39-pattern
state, select nine more original-current responses using only their
unbalanced physical work. Re-integrate those fields and re-solve all
48 amplitudes. No geographic footprint selects a response. The
voltages below are in mV on the *same* preselected drive.

.. csv-table::
   :header: "Circuit", "39 free", "Old FAC amplitudes held", "48 free", "Worst drive at 48"

   100 km (P208/T384), −96.812, +2.955, +4.450, 62.180
   500 km (P208/T208), +256.963, +37.589, +42.843, 88.513
   250 km control (P208/T208), −110.231, −16.174, −18.013, 35.809

The last column maximizes the absolute voltage over the normalized
three-drive space; it need not use the original drive. At 100 km,
the independent poloidal and toroidal voltages are +3.296375 and
−3.291925 V. At toroidal observation degrees 208, 256, 320 and
384 the *same* rates give totals of −24.625, −16.462, +2.820 and
+4.450 mV. The highest observed degree does not bound the remaining
tail. The native 100 km perimeter gives −5.402 mV.

On the 500 km footprint the second old-current readjustment removes
219.374 mV at fixed FACs. Releasing them changes the voltage by
−0.081 mV from the effective drive and +5.336 mV from the effective
magnetic work. Their sum reproduces the geographic observation to
0.00011 mV across all measured cases and prescribed drives. The
extreme energy ratios of the six relaxed FAC combinations are now
0.872 and 1.000 (previous update: 0.197 and 0.999). This shows why
the second update transfers to held-out circuits; it does not prove
that every unrepresented current is balanced.

On these 48-pattern rates the largest closed-patch Ampère errors are
52.88%, 9.11% and 2.53% on fields 48/140, 96/140 and 128/96. Only
the middle field is the solved magnetic field. Its upper-connected and
crossing errors are 0.0065% and 0.0172%, respectively. The new
poloidal and toroidal self-work blocks agree with volume integration
to relative Frobenius differences of :math:`1.95\times10^{-15}` and
:math:`2.54\times10^{-14}`; this is switch work, not energy balance on
an evolving trajectory.

To isolate the field error, keep these current rates, longitude order
140, 288 longitude quadrature points and integration order 10 fixed.
At 48, 96, 112 and 128 meridional intervals the largest closed-patch
errors are **52.882%, 9.110%, 3.576% and 2.533%**. With 128 intervals,
increasing the quadrature to 384 points and order 12 changes 2.533405%
to 2.533404%. Thus on these finite patches the main discrepancy is
meridional magnetic-field resolution, not longitude quadrature. The
128-interval field is an independent observation of the same current
rates, not a re-solve. This control is distinct from Faraday balance.

:download:`48-pattern re-solve <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-shared-six-FAC-K96-m140-switch-20261126-second-screening-switch.npz>`;
:download:`independent Faraday circuits <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-shared-six-FAC-K96-m140-switch-20261126-second-screening-switch-Faraday.npz>`;
:download:`same-rate Ampère tests <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-shared-six-FAC-K96-m140-switch-20261126-second-screening-switch-Ampere.npz>`;
:download:`matched field and quadrature controls <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-shared-six-FAC-K96-m140-switch-20261126-second-screening-switch-matched-Ampere-convergence.npz>`.

**All current equations on these same rates.** On the 96-interval
field the original-current residual falls from 0.2450% to 0.0652%
of the forcing norm. The five undriven compact-current equations
now give (−17.19, −0.20, −9.18, −38.97, +10.97) mV. The first
of these gives −17.186 mV, versus −17.181 mV on its independently
evaluated native perimeter. Its response to the last three FACs
accounts for −16.323 mV. Holding the nine applied loads individually
fixed, every combination of the last three FAC loads retains only
20.8--26.2% of the previous original-current residual norm. The
corresponding range was 15.0--27.9% in the preceding update. These
are measured contractions in the old inverse-energy metric, not a
bound on all omitted currents.

Use the geographic adjoint rows frozen *before* this solve. Across
39 → 48 patterns, compare the signed observed change with the change
in the independently tested original-current work, in mV:

.. csv-table::
   :header: "Circuit", "Observed", "From original-current equations", "Remainder"

   100 km, +101.262, +102.845, −1.582
   500 km, −214.120, −214.236, +0.116
   250 km control, +92.218, +91.481, +0.737

At 500 km the *remaining* +42.843 mV splits into +44.353 mV on
the approximate adjoint and −1.510 mV on its complement. At 100 km
the corresponding split is −4.774 + 9.224 = +4.450 mV. The small
100 km result is not an independently small error in each term.
For all unit drives the 500 km geographic operator changes by at
most 0.35 mV between observation cutoffs 144 and 208, versus an
88.51 mV voltage on the worst drive. These are observed differences,
not continuum error bounds.

The 500 km adjoint term comes from +0.640 mV of upper-drive
imbalance, +0.894 mV from the first three FAC loads, and +42.819 mV
from the last three. On the coarser mesh the latter contribution is
+39.694 mV. This identifies a specific remaining load, not a missing
voltage to impose. The :download:`frozen 96-interval budget
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-shared-six-FAC-K96-m140-switch-20261126-second-screening-switch-frozen-geographic-current-budget.npz>`
and :download:`48-interval control
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-shared-six-FAC-K48-m140-switch-20261126-second-fixed-fine-responses-switch-frozen-geographic-current-budget.npz>`
retain each FAC's signed contribution for every drive.

Re-solve with exactly the same 48 physical patterns on 48 instead of
96 magnetic field intervals: the 100, 500 and 250 km voltages become
+4.917, +40.382 and −16.037 mV, respectively. The two meshes give
the same attribution of the 500 km *change* to within 0.12 mV each.
Rebuilding the magnetic work and forcing on both meshes from all
5,851 individual equations, then re-solving with either orientation
of the measured cross work or their symmetric average, moves none
of the fixed-drive voltages by more than 0.013 mV.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/bisected-apex-second-FAC-screening-field-control-20261126.png
   :alt: The 500 km error rises when three more FACs are freed, then falls on both meshes as the original currents are allowed to readjust. The 100 km error changes sign at the last update.

   Every point on the left is a free re-solve. On the right, the
   signed work decomposition explains the last change on the finer
   mesh without fitting a loop or changing a boundary law.

:download:`Both field meshes and the work decomposition <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-second-FAC-screening-field-control-20261126.npz>`;
:download:`individual fine-field current equations <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-shared-six-FAC-K96-m140-switch-20261126-second-screening-switch-current-equations.npz>`;
:download:`same sources, coarse-field equations <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-shared-six-FAC-K48-m140-switch-20261126-second-fixed-fine-responses-switch-current-equations.npz>`.

**Where the six selected FACs are insufficient.** Independently
expand the summed original currents on all 416 Green source nodes;
add the six fine FACs and reconstruct the poloidal field. Its
source-work and volume integrals agree to a relative Frobenius
difference of :math:`9.8\times10^{-16}`. Its energy matrix agrees
with the solve to :math:`9.7\times10^{-9}`; the independently
reconstructed toroidal matrix on 191 physical shells agrees to
:math:`4.2\times10^{-13}`. These matrices include all cross terms
between the two free solutions and the three driving fields.
They describe magnetic rate fields, not energy along a time history.

Next pair the actual fields with **all** 24 balanced apex-current
contrasts at real Fourier orders 0--80: 3,864 tests.
None of these closed currents has direct upper-gradient work, so the
sum of its poloidal and toroidal work must vanish at equilibrium.
Testing only the six selected directions gives a largest defect of
:math:`3.4\times10^{-16}` in model work units; this hides the
remaining imbalance. The ratio of the 48-pattern to 39-pattern
residual norm is **0.805** on the fixed drive, and 0.774, 0.742 and
0.789 on the three individual drives. Over *all* linear combinations
the ratio ranges from **0.716 to 1.028**. Thus the wider equations
have not uniformly converged. The norm is dual to
:math:`L^2(du\,dv)` of FAC density in traced apex coordinates; it
is neither a voltage nor a fraction of the magnetic energy.

On the normalized drive attaining the 1.028 ratio, all three
geographic circuits nevertheless improve: the respective 100, 500
and 250 km errors go from −114.71, −9.59 and +21.63 mV to
−25.10, −1.66 and +0.75 mV (drive sign chosen once for both
solutions). Even the largest residual over all unit physical drives
falls from :math:`3.53\times10^{-4}` to :math:`2.63\times10^{-4}`,
although this individual direction worsens. These are different
tests of convergence.

There is no contradiction with magnetic-energy minimization. The
39-dimensional trial is contained in the 48-dimensional one. On
the common discrete field, Galerkin orthogonality gives
:math:`\|\dot b_{48}\|_H^2-\|\dot b_{39}\|_H^2=\|\dot b_{48}-\dot b_{39}\|_H^2`
for their magnetic rates. The increment evaluated in this Gram has
0.177% of the final magnetic norm on the fixed drive; its squared
norm reproduces the energy difference to relative
:math:`9.0\times10^{-11}` over the drive Gram. This identity does
not imply monotone error in a particular circuit or FAC test.

Hold the fields and sources fixed and repeat every test integral.
Increase poloidal meridional/longitude quadrature from 10/384 to
14/512 and toroidal meridional quadrature from 10 to 16; its
longitude phases are paired analytically. On both solutions and
every drive, the norm of the change in the full residual is below
:math:`5.6\times10^{-12}` times the original residual norm.
This checks the test integration on a fixed reconstructed field,
not the accuracy of the field itself.

At 48 patterns, 97.3% of the fixed-drive squared norm is at
longitude orders 0--32. The strongest single apex interval is
1.230--1.245 Earth radii, well inside the upper surface at 1.5.
This is evidence of missing *resolved* current response in the
tested approximation. It does not prove that the continuum magnetic
or boundary equations are inconsistent, or that an observer at an
infinitesimal distance from the sheet must converge pointwise.

A simple example does not need a norm or a rapidly varying current.
Take just the longitude mean of each apex contrast. Divide its work
by :math:`2\pi` before converting to volts: this gives each of the
two unit-integral lobes unit total current over longitude, in
opposite directions. It measures **work per unit current** of the
pair, not a parallel electric-field drop. The target is zero.
For contrast 16 (zero-based), the fine cubic has support at apex
radii 1.365--1.403 and its broader opposite lobe at 1.350--1.425.
Neither touches the upper boundary. On the fixed drive the signed
voltage changes from **−12.544 to −12.989 mV**; the latter is
**+9.581 mV poloidal and −22.570 mV toroidal**. The RMS over all
24 such longitude-mean pairs changes from 5.287 to 5.884 mV.
Longitude mean is in the traced field-line chart, not geographic
axisymmetry. This provides a finite, interior check distinct from
both the three geographic ribbons and the six selected FACs.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/bisected-apex-shared-six-FAC-39-and-48-broad-tests-20261126-closed-FAC-work.png
   :alt: Both solves leave work on low longitude orders and on closed lines with apex radii well below 1.5 Earth radii.

   Fixed physical drive; both distributions use the 39-pattern
   squared norm as their common scale. The distribution over apex
   radius is divided by cell width.

:download:`Full poloidal and toroidal work, by current and drive <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-shared-six-FAC-39-and-48-broad-tests-20261126-balance.npz>`;
:download:`independent quadrature repeat on both fixed fields <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-shared-six-FAC-39-and-48-broad-tests-20261126-balance-refined-test-quadrature.npz>`;
:download:`six retained plus three residual-selected FACs <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-K96-48-free-six-plus-three-closed-FACs-20261127.npz>`;
:download:`nine original-current response directions <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-K96-48-free-old-current-response-20261127.npz>`.
The new test currents are bounded differences of unit-integral cubics,
not new boundary data. No measured ribbon chose them.

**Next comparison, specified before the new rates.** Keep all 48
trial patterns and add the three physical currents representing the
48-pattern residual on the three drives. Release all 51 amplitudes
on exactly the same field. Before interpreting a change, compare
the new fields acting on the previous rates with the independent
work measured above; mutual magnetic work must agree in the two
orientations. Recheck the three fixed geographic circuits, the
interior longitude-mean pair, all 3,864 work tests and the finite
Ampère patches on the new rates. Making the three new equations
zero is not evidence for the other tests. Retain separate tests of
how the original currents respond to the new FACs. This is still
the switch gate, before a steady or dynamical validation.

.. _igrf-nine-fac-switch:

**Result: adding three closed FACs does not converge the switch.**
Keep the same three drives, 96-interval field, 48 retained patterns,
normal-rate conditions and boundary laws. Give the three new FACs no
direct upper load and re-solve all 51 amplitudes. Two independent
measurements on the original fixed drive give:

.. list-table:: Signed lower-circuit voltage in mV (target: zero)
   :header-rows: 1

   * - Physical footprint
     - Solve field, 48 → 51
     - Geographic reconstruction, 48 → 51
   * - Held-out 100 km
     - −5.40 → −974.72
     - +4.45 → −966.79
   * - Held-out 500 km
     - +44.44 → +82.56
     - +42.84 → +80.86
   * - Represented 250 km control
     - −17.18 → −156.15
     - −18.01 → −157.48

The geographic poloidal cutoff is 208; the toroidal cutoffs are 384
and 208 at 100 and 500 km respectively. Lowering the 100 km toroidal
cutoff to 208 gives −996.96 mV on the new rates. The extra observed
band matters, but it cannot explain the change seen in both fields.
On the smaller circuit the signed change separates into **−883 mV**
from the original currents, **+554 mV** from the previously released
six FACs and **−642 mV** from the three new FACs. None of these
three pieces alone is the observable. Alternatively, eliminate the
original trial currents at each fixed FAC amplitude. This groups each
FAC with the magnetic response it induces in the original currents.
In those coordinates the combined contribution from the three new
loads is **−965.80 mV** of the **−971.24 mV** change at 100 km,
and **+36.42 mV** of the **+38.02 mV** change at 500 km. This
bookkeeping identifies the loads; it does not assert that the
original trial has fully equilibrated them.

In detail, let :math:`x` contain the original current patterns and
:math:`y` the physical FAC amplitudes. At fixed :math:`y`, the magnetic
work equation is :math:`H_{oo}x=-U_o d-H_{of}y`, where :math:`d` is the
upper drive. A signed circuit :math:`V=h_o x+h_f y` then measures

.. math::

   V=-h_o H_{oo}^{-1}U_o d
     + (h_f-h_o H_{oo}^{-1}H_{of})y .

The inverse here denotes a linear solve in the represented original
currents. The second term includes each FAC **and** the original
current it induces. This is why adding only FAC shapes and increasing
the observer degree are not substitutes for resolving their loads.

The field correction has just **0.218%** of the preceding magnetic
norm on this drive. Its small energy does not guarantee small flux on
a specified footprint. Integrating the new currents against the old
free fields or reversing source and test gives the same net mutual
work to :math:`1.3\times10^{-9}` relative over the three drives.
After allowing the 48 retained patterns to readjust, the new-current
magnetic energies are 70.0--81.3% of their unrelaxed values. The
three additions are not nearly redundant magnetic modes. This rejects
this particular 51-pattern switch on resolved scales; it is neither
a test of a time history nor a disproof of continuous inductive mapping.

**Check the energy of the change itself.** Subtract the 48-pattern
current from the 51-pattern current *before* reconstructing its
poloidal field on the 416 source nodes. Write :math:`D=\|\delta
\dot b\|^2` for the total magnetic work norm squared of the change.
On the fixed drive, :math:`D` is only :math:`4.7563\times10^{-6}` of
the preceding magnetic work. Direct integration of the squared
poloidal field gives :math:`0.2813599366D`, compared with
:math:`0.2813599371D` in the solve. The signed interaction
:math:`\langle\dot b_{48},\delta\dot b\rangle_P` gives
:math:`+0.2526281D`, compared with :math:`+0.2526413D` in the solve.
Independently accumulating the toroidal fields on all 191 shells
gives :math:`0.7186400615D` for their increment and
:math:`-0.2526413D` for their signed interaction. The two measured
increments sum to :math:`0.9999999980D`; the signed interactions
cancel to within :math:`1.33\times10^{-5}D`. Agreement on
the large total alone would not check either term. This is magnetic
*rate* work, not the energy balance of an evolving trajectory.

:download:`Direct increment: source, volume and solved poloidal work <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-48-and-51-free-all-current-tests-20261127-direct-increment-energy.npz>`.

On these same rates, superposing the stored spectra of each original
FAC and sheet reproduces a fresh transform of their summed currents
on all 416 radii. Across the three drives the relative source-array
error is below :math:`5.8\times10^{-11}` on either solution and
:math:`8.8\times10^{-9}` on their smaller difference. This permits
reuse of source fields on this geometry; it does not improve their
physical resolution.
:download:`Source-superposition check by radial packet and drive <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-48-and-51-free-all-current-tests-20261127-source-superposition-check.npz>`.

**Other checks on the same rates.** On the 51-pattern currents, the
worst closed-patch Ampère defect is **8.33%, 3.54%, 2.59%** on
96, 112 and 128 meridional field intervals. The corresponding
crossing-patch defects are **0.0165%, 0.00484%, 0.00314%**. Each is
the largest absolute circulation error divided by the largest absolute
transported current in that group on the fixed drive. Only the first
field was used in the solve. Independently, on all three footprints
through geographic degree 208, applying a reciprocal voltage row
to the nine physical FACs reproduces their directly observed fields
to relative :math:`4.7\times10^{-15}` (poloidal) and
:math:`2.5\times10^{-15}` (toroidal). This tests the implementation of
the two observers at the same cutoff; it is not a harmonic-tail bound.

**Test the other closed currents, not only the nine released.** On
the same 48- and 51-pattern rates, independently integrate magnetic
work on all 3,864 bounded pairs. Their residual norm grows by
**38.8% on the fixed drive**. Across all combinations of the three
drives the new/old norm ratio ranges from **0.960 to 1.564**. The
nine selected equations, in contrast, have a combined residual only
:math:`4.9\times10^{-9}` of its preceding value.

There is a reason: the three added current directions were the
density-space representatives of the preceding three drive residuals.
Satisfying their work equations makes the new residual orthogonal to
the preceding ones in this norm. The largest measured absolute
overlap between normalized old and new residual combinations is
:math:`1.4\times10^{-8}`. Orthogonality does not make the new
residual small. **99.2%** of its squared norm on the fixed drive
is at longitude orders 0--32; the strongest order is 7. The
preselected interior longitude-mean pair (no upper contact) changes
from **−12.99 to +25.81 mV**, against zero. Its poloidal part moves
only +9.58 → +9.83 mV, while its toroidal part changes sign,
−22.57 → +15.98 mV. The RMS over all 24 mean pairs grows from
5.88 to 13.85 mV. Thus neither the geographic observer nor a
microscopic neighbourhood of the separator is needed to see failure.

:download:`All 3,864 current tests on both solutions <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-48-and-51-free-all-current-tests-20261127-balance.npz>`.

**Actually change the field used to solve the currents.** Repeat
both the 48- and 51-pattern free solves on 48 instead of 96
meridional intervals. The physical current coordinates, their applied
work and every retained poloidal action are identical; the three new
FAC shapes are frozen, not re-selected. Longitude order, geometry,
radial quadrature and geographic observer are also fixed.

.. csv-table:: Fixed-drive signed voltage, mV; each column is a free solve
   :header: "Circuit", "48 patterns / 48 intervals", "51 / 48", "48 / 96", "51 / 96"

   100 km (P208/T384), +4.92, −986.43, +4.45, −966.79
   500 km (P208/T208), +40.38, +64.13, +42.84, +80.86
   250 km control (P208/T208), −16.04, −144.37, −18.01, −157.48

At 100 km the source-space change is −991.35 and −971.24 mV on the
two fields. Refining the solved field with all 51 amplitudes free
moves the result by +19.64 mV, not by a volt. At 500 km the
corresponding field change (+16.74 mV) is comparable to the source
change (+23.74 and +38.02 mV). These are two refinement levels,
not an asymptotic error bound. The field resolution also has a
distinct signature in Ampère: on the coarser 51-pattern rates the
closed-patch defect is 51.27% in the solved field and 9.03% in the
96-interval observation, compared with 8.33% after actually re-solving
on 96 intervals.

:download:`Coarse-field re-solves on the identical sources <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-K96-48-free-six-plus-three-closed-FACs-20261127-51-free-K48-field-control.npz>`;
:download:`same geographic circuits <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-K96-48-free-six-plus-three-closed-FACs-20261127-51-free-K48-field-control-Faraday.npz>`;
:download:`same Ampère patches <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-K96-48-free-six-plus-three-closed-FACs-20261127-51-free-K48-field-control-matched-Ampere.npz>`.

**Does the unfinished current response predict the voltage change?**
Independently pair the fields of the nine FACs with all 5,845 original
current equations. Reversing the orientation of the poloidal cross
work between the 48 retained and three new trial fields agrees to
:math:`3.0\times 10^{-9}` relative; the resulting current amplitudes
agree to :math:`1.9\times 10^{-10}` or better in relative norm.
The original-current residual norm on the fixed drive nevertheless
grows from **0.0652% to 0.2054%** of the forcing norm, using the
same inverse-work metric in both trials.

Use the geographic loop as an *observer*: apply the same frozen
original-current adjoint as before, without changing the rates.
The signed prediction versus the observed **change**, in mV, is
**−973.46 vs −971.24** at 100 km, **+38.32 vs +38.02** at
500 km and **−139.04 vs −139.47** on the 250 km control. There is
also a check without an approximate inverse: the represented
control's own undriven original-current equation gives **−156.15 mV**,
of which **−139.44 mV** is its unbalanced response to the three new
loads. Here *represented* means that the physical control is one of
the 5,845 underlying currents. Its equation is not separately imposed
in the 51-pattern solve; only linear combinations of those equations
are imposed. These results locate the large change in this trial. The
adjoint remainder (e.g. **+11.45 mV** at 100 km on the new rates)
is **not** a bound or a prediction of the fully equilibrated voltage.

The targeted re-solve keeps all nine FACs free and adds twelve original
current responses: one per drive and one per unit FAC load. The first
nine directions are unchanged from the independent 48-pattern residual;
the last three respond to the newly introduced loads. Their *actual*
magnetic work and the resulting held-out voltages must be measured.

**Prediction fixed before the 63-pattern re-solve.** All the cross work
of those twelve responses with the 51 retained patterns is already
known from the individual current equations. Only their 12-by-12
self and mutual work matrix :math:`G` is new. As a diagnostic only,
replace :math:`G` by the work of the old preconditioner on the same
currents; keep all cross work, forcing and circuit measurements fixed.
At 100 km this predicts **+25 mV** with FACs held and **+11 mV** with
all FACs free; at 500 km, **−9 mV** held and **+89 mV** free.
These numbers are **not bounds**. In particular, accurately accounting
for the previous voltage change does not predict the next equilibrium.

The same substitution can be checked against two earlier physical
re-solves. For the 39 → 48 change it predicts **−121 mV** on the
free 500 km circuit, but the measurement is **+43 mV**. Replacing only
the poloidal part of :math:`G` by its measured value gives **+35 mV**;
replacing only the toroidal part gives **−102 mV**. For the 30 → 39
change the free 100 km prediction is **−308 mV**, whereas using the
measured poloidal part gives **−101 mV**, versus **−97 mV** observed.
Using both measured parts recovers both earlier re-solves to within
**0.4 µV** on every fixed-drive circuit/cutoff. This identifies a
specific limitation of the *preconditioner*, not a new physical
assumption or permission to omit the toroidal work.

:download:`Pre-solve prediction and exact load/circuit factors <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-K96-48-free-six-plus-three-closed-FACs-20261127-51-free-balanced-63-work-prediction.npz>`;
:download:`30 → 39 component check <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-shared-six-FAC-K96-m140-switch-20261126-screening-switch-poloidal-toroidal-prediction-check-20261127.npz>`;
:download:`39 → 48 component check <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-shared-six-FAC-K96-m140-switch-20261126-second-screening-switch-poloidal-toroidal-prediction-check-20261127.npz>`.

.. _igrf-63-switch:

**Result: 63 freely re-solved current patterns.** Integrate the work
of all twelve original-current responses, including their mutual
work, before re-solving. None of the three footprints is used in
selecting them. The circuit target remains zero.

.. csv-table:: Fixed-drive geographic Faraday residual (mV)
   :header: "Circuit", "51 free", "New responses with FACs held", "63 all free", "63 all free, solve field"

   100 km (P208/T384), −966.79, −83.97, −359.74, −365.90
   500 km (P208/T208), +80.86, +4.15, +20.27, +21.90
   250 km control (P208/T208), −157.48, −12.38, −67.17, −62.98

All three fixed-drive circuits improve, but the physically free
solution is not the held-FAC diagnostic. At 100 km the observed
poloidal and toroidal voltages are **+3.1334 and −3.4931 V**.
Decreasing the toroidal observation cutoff from 384 to 208 changes
their sum from −359.74 to −389.78 mV: a real observation effect,
not an explanation for the full residual. The worst voltage in the
three-drive span falls from 1,582 to 543 mV at 100 km and from 551
to 219 mV at 500 km. The new currents' poloidal and toroidal
self/mutual work blocks agree with independent volume integration
to relative :math:`2.5\times10^{-15}` and :math:`4.9\times10^{-15}`,
respectively. The source/volume check does not test the circuit.

The pre-solve prediction of +11.22 mV at 100 km was **wrong**.
Keeping the prediction's exact forcing and cross terms but measuring
the missing poloidal work gives −347.56 mV; measuring only its
toroidal part gives −19.74 mV. Using both gives the observed
−359.74 mV (all fixed-drive replays within 0.37 µV). This isolates
an error in estimating the new currents' magnetic work with the old
preconditioner. It does **not** show that the degree used to compute
the new poloidal field is sufficient.

**Change the poloidal field used in the solve.** For every original
current, separating sheet and added FAC, measure poloidal work
separately at each geographic SH degree on the 416 radial source
nodes. Different degrees are orthogonal; within each degree retain
all orders and the full matrix of mutual terms. A solve through
degree :math:`L` uses :math:`T+\sum_{\ell\leq L}P_\ell`.
Change neither the toroidal work, physical current shapes nor imposed
boundary work. Cross five cutoffs with three nested current trials.
Apply the *unchanged* independent geographic observer after each
free solve; its own cutoffs are not the degrees in the left column.

.. csv-table:: Fixed-drive residual on the same 100 km circuit, mV
   :header: "Poloidal solve degree", "48 patterns", "51 patterns", "63 patterns"

   32, +3.08, −985.10, −330.17
   48, +1.98, −976.27, −351.69
   64, +6.47, −966.57, −352.37
   80, +6.66, −965.43, −356.44
   96, +4.44, −966.82, −359.75

Thus 51 → 63 removes more than 600 mV at each degree from 64
through 96, whereas 80 → 96 moves the free 63-pattern voltage by
only −3.31 mV. The 500 km residual is +14.70, +18.99, +20.27 mV
at 64, 80, 96: field resolution matters on the scale of the smaller
observable. This does not bound omitted degrees above 96. The
per-degree independent volume and source matrices agree to relative
:math:`1.7\times10^{-14}` or better. The independent reassembly at
96 reproduces all three previously saved fixed-drive circuits to
within 0.04 mV at all three trial sizes. No degree was chosen to
make a circuit voltage small.

:download:`Degree-resolved work of the physical source fields <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-K96-48-free-six-plus-three-closed-FACs-20261127-51-free-balanced-63-poloidal-degree-Gram.npz>`;
:download:`all fifteen re-solves <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-K96-48-free-six-plus-three-closed-FACs-20261127-51-free-balanced-63-poloidal-degree-re-solves.npz>`;
:download:`geographic circuits on all fifteen <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-K96-48-free-six-plus-three-closed-FACs-20261127-51-free-balanced-63-poloidal-degree-Faraday.npz>`.

On the same 63-pattern rates, the closed-patch Ampère discrepancy is
8.02%, 5.53% and 4.17% at 96, 112 and 128 meridional intervals.
The crossing-patch discrepancies are respectively 0.0106%, 0.0103%
and 0.00647%. Refining the observation field helps, but the 128-interval
closed-patch result is worse than the 2.59% for the previous currents.
These are finite-area current tests, not an acceptance of the trajectory.
The fixed drive need not give the largest relative current error. On
the 44 closed patches the *maximum relative RMS* discrepancy over all
three-drive combinations is 34.12%, 11.07% and 8.04% on the same
96/112/128 fields. This is the square root of the largest generalized
eigenvalue of the patch error Gram against the transported-current
Gram, not a percentage with a possibly vanishing individual patch
current in its denominator.

**What the independent current equations say.** The natural test of
original current 77 has zero applied work. Its equation gives
**−62.990 mV**, versus **−62.983 mV** around its native 250 km
control. Thus an unsatisfied *represented original current equation*
is independently visible in the magnetic circuit, not merely in a
matrix residual. It is not one of the 63 fitted equations. The
old-inverse-weighted original-current residual decreases from
0.2054% to 0.1743% of the forcing norm on the fixed drive. Using
the frozen adjoint on the independently tested original equations
attributes −356.27 mV of the 100 km residual of −359.74 mV to
unfinished original-current response. The terms due to the applied
upper drive, and the three successive groups of three FACs, are
+0.02, −0.28, −3.00 and −353.01 mV. The remaining −3.47 mV is
**not** a bound on the fully equilibrated result.

**Which part of an actual footprint has nonzero work?** Project its
two signed FAC lobes in physical apex measure :math:`du\,dv`, without
using any voltage. Keep one unit of current per lobe, the measured
footprint widths and the same magnetic rates. Test the projected
current against the *individual* original equations. No inverse of a
magnetic operator is needed. The independent geographic circuit is
still evaluated on the full footprint. This equivalence of lower return
paths uses the zero normal-rate increment at the switch; it is not a
prescription for time-dependent ribbons.

.. csv-table:: Fixed-drive work on the held-out 100 km circuit (mV; target zero)
   :header: "Free patterns", "Original smooth FAC family", "All 48 apex cells, same longitude order", "Full geographic circuit"

   48, −4.58, −4.12, +4.45
   51, −977.70, −972.45, −966.79
   63, −358.34, −348.52, −359.74
   75, −88.51, −82.54, −93.83

The original smooth family has 24 apex cells and real longitude orders
through 80; its individual equations are available but not all are
enforced by the reduced solve. At 63 patterns its 100 km work through
orders 16, 32 and 80 is **−105.2, −356.2 and −358.3 mV**. Although
62.1% of the 100 km footprint's density norm lies outside this family,
that is *not* 62.1% missing voltage. For the 500 km footprint the
original-family and geographic values are **+22.14 and +20.27 mV**.
Over the three-drive span, the largest difference between original-family
work and full geographic voltage is **40.13 mV** at 100 km and **3.93 mV**
at 500 km, versus maximum full voltages of 543.17 and 219.17 mV.
These are norms of signed differences, not differences of maxima.
Thus a substantial failure is already present in spatially smooth
current equations; resolving the finest footprint detail cannot remove
that failure on these rates. This does not predict the voltage *after*
the currents equilibrate or certify the Faraday mapping in general.

:download:`48 and 51: footprint projections and signed work by order <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-51-free-footprint-equation-split-20261127-by-order.npz>`;
:download:`51 and 63: the same tests <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-63-free-footprint-equation-split-20261127-by-order.npz>`.

**Whole-family check, with no footprint chosen.** There are 3,541
independent smooth FAC tests on 24 apex cells, and 7,405 on 48
cells, both through longitude order 80. The longitude mean of a
net-current source is excluded. For each longitude phase,
orthonormalize the radial densities in :math:`du\,dv`, with the old
functions first. Summing the squared work on these orthonormal tests
gives the squared maximum voltage over all unit-density tests. This
separates the original equations from the *orthogonal* fine
complement, not merely the work of fine-minus-coarse lobe pairs.
It is a measure of current-equation error, not an energy or a bound
on the continuum solution.

.. csv-table:: Closed-current residual norms on the fixed drive (V per unit density norm)
   :header: "Free patterns", "Original smooth family", "Orthogonal fine part", "Complete smooth family"

   48, 0.05864, 0.22185, 0.22947
   51, 0.65211, 0.21548, 0.68679
   63, 0.26194, 0.19700, 0.32775
   75, 0.05910, 0.20014, 0.20868

Releasing three FAC amplitudes makes the **original** smooth error
11.1 times larger while the orthogonal fine error barely changes.
Adding twelve induced-current responses reduces the complete norm to
0.477 of its 51-pattern value, but it remains 1.428 times its
48-pattern value. This is not peculiar to the fixed drive: the
63-to-48 ratio is **1.166 to 1.831 over every drive combination**.
At 63, 97.7% of the squared fixed-drive residual is at orders 0--32.
This independently supports improving the current response before
paying for higher spatial cutoffs.

At 75 the complete norm improves again, to **0.637** of the 63 value
on the fixed drive (0.525--0.699 over all drives). The original smooth
part is almost back to its 48-pattern level. But the orthogonal fine
part *increases* by 1.2--3.8% for every drive combination, and now
accounts for **92.0%** of the fixed-drive squared norm. Relative to
48 patterns the complete norm ratio is **0.909** on the fixed drive
and 0.685--1.052 over its span. The largest remaining error across
the whole current space is thus different from the one measured by
the particular 100 km circuit. Keep the cheaper fixed-FAC-space
response refinement as a control; to address the other error, enrich
the charge-balanced FACs *together* with their induced original
currents, and continue to use independent circuits only as observers.

:download:`Complete physical-current norms at 48 and 51 <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-51-free-complete-closed-current-norm-20261127.npz>`;
:download:`complete norms at 51 and 63 <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-63-free-complete-closed-current-norm-20261127.npz>`.
:download:`Complete norms at 63 and 75 <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-complete-closed-current-norm-20261127.npz>`;
:download:`retested by direct poloidal field integration <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-complete-closed-current-norm-20261127-direct-P-q14-n512.npz>`.

**What do three more closed FACs actually add?** Freeze three combinations
of the bounded, charge-balanced pairs from the 75-pattern current-work
residual alone. Neither the fixed drive's circuit voltage nor an observer
enters this choice. The original nine source densities are unchanged.
The net meridional current of each new pattern, tested phase by phase,
is below :math:`3.4\times10^{-16}` times its largest unsigned integral.

For a prospective test, remove the complete coarse density space from
both the selected FACs and the work residual in :math:`L^2(du\,dv)`.
The unit-integral longitude-return profile is admissible for nonzero
orders but not for the longitude mean. Of the squared residual left in
this orthogonal complement, the nine FACs span **0.0253%** on the fixed
drive. The twelve span **60.6%** (60.1--72.1% over all three-drive
combinations). This is a measure of the equations the trial can test
on the **previous rates**, not an expected voltage reduction. The
remaining fine part is measurable and is not set to zero.

Integrate the three new poloidal source spectra on the same 416 radial
nodes and keep the spectra of the original nine. Recompute the field
and *all* self and mutual work. The nine-current work block is unchanged.
The new self and old--new mutual work blocks differ from the independent
magnetic-volume integrals by relative :math:`1.8\times10^{-15}` and
:math:`7.4\times10^{-15}`, respectively. Projecting the new fields off
the previous nine leaves **78.6--93.0%** of their squared *poloidal*
magnetic norm, depending on the linear combination. This does not
measure their independence from the entire original current and sheet
family or bound the error in the source quadrature.

Two distinct re-solves are needed: induced original currents with the
nine FACs held as a *space* (their amplitudes remain free); and twelve
free FACs with their induced original and sheet currents. The three
premeasured geographic circuits give a common, independent degree-208
comparison. They do not supply a degree-384 result for the new FACs.
The observation, the magnetic field, and the source integration must
not be refined or interpreted interchangeably.

:download:`Charge and density of all twelve current patterns <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127.npz>`;
:download:`measured work in the two trial spaces on the same rates <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-test-coverage.npz>`;
:download:`held-out degree-208 circuit rows, before re-solving <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-geographic-observer-L208.npz>`.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/closed-smooth-equation-coverage-through-75-20261127.png
   :alt: The projected and full 100 km circuits closely track one another. At 75 patterns the original-current error is nearly back at its 48-pattern level, but the independent fine part remains large.

   Same fixed drive in both panels. A nearly zero circuit at 48
   patterns is not a nearly zero residual across all current tests.
   The complete norm is the two orthogonal parts added in quadrature.

Independently integrate all 3,864 bounded closed test pairs. The
work norm on the fixed drive falls to **0.740** of the 51-pattern
value; over *all* three-drive combinations the ratio spans **0.690
to 0.930**. Yet relative to the 48-pattern solve, the fixed-drive
ratio is **1.027** and the all-drive range is **0.690 to 1.348**.
The interior longitude-mean pair changes from +25.81 to **+6.08
mV** (zero required); 95.3% of the remaining squared norm is at
longitude orders 0--32. At fixed field, increasing the poloidal
test quadrature from 10/384 to 14/512 changes the work by less
than :math:`5.1\times10^{-12}` of the residual norm on either
solution for every drive. The nine free FAC equations remain below
:math:`6\times10^{-9}` of their common pre-release residual scale.

The signed energy check uses these same rates. For :math:`D=
\|\dot b_{63}-\dot b_{51}\|^2`, direct poloidal volume work
and toroidal shell work give :math:`0.207815361D` and
:math:`0.792184645D` on the fixed drive. The old-field/increment
interactions are :math:`-0.173209945D` and :math:`+0.173201978D`.
The source spectra here reuse physical basis fields. Directly
integrating the summed original currents on 56 lower, interior and
upper radial nodes reproduces the small source change to relative
:math:`2.7\times10^{-8}` or better on each sampled packet and drive.
These are switch checks, not dissipation or energy closure in time.

.. _igrf-75-switch:

**75-pattern free re-solve.** Keep all nine FAC amplitudes free, use
the same geometry, fields and boundary laws, and integrate another
original-current response for each of the twelve physical loads.
The held-out 100 km and 500 km circuits give **−93.83 and −6.30 mV**,
versus −359.74 and +20.27 mV at 63. The 250 km represented control
changes from −67.17 to **−14.49 mV**. These are geographic measurements;
in the solved field the same three values are −100.16, −4.73 and
−10.41 mV. Over all normalized combinations of the three imposed
drives, the maximum falls from 543.17 to **112.50 mV** at 100 km and
from 219.17 to **39.08 mV** at 500 km. The second preselected 100 km
drive, however, moves from +0.68 to −7.91 mV. Lowering the toroidal
observation cutoff from 384 to 208 moves the fixed-drive 100 km
result from −93.83 to −123.71 mV; observation error now matters on
the tens-of-millivolts scale.

Integrate the 75-pattern poloidal field directly against the smooth
currents at quadrature 14/512, independently of the individual
poloidal work rows. Pair with the toroidal work of the *same* rates.
On the 100 km footprint, the original smooth family gives −19.15,
**−88.91** and **−88.51 mV** through longitude orders 16, 32 and 80.
The corresponding 500 km and 250 km order-80 values are −4.45
and −10.34 mV. Thus a substantial part of the remaining 100 km
defect is still a smooth original-current equation error, not a
requirement to sample to metres from the separating sheet.
Compared with the individual equations, this independent poloidal
integration changes every projected component in the two-state packet
by less than 0.007 µV. The physical 250 km control gives −10.409 mV
in the native field versus −10.417 mV in its own work equation.
:download:`Footprint tests from individual equations <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-footprint-equation-split-20261127-by-order.npz>`;
:download:`same footprints from direct poloidal work <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-footprint-equation-split-20261127-by-order-direct-P-q14-n512.npz>`.

The new poloidal and toroidal self/mutual work blocks agree with
independent volume work to relative :math:`9.2\times10^{-16}` and
:math:`1.2\times10^{-14}`. On the same rates the closed-patch
Ampère discrepancy is 8.09%, 5.81%, 4.40% at 96, 112, 128
meridional intervals (worst three-drive RMS: 33.80%, 10.89%, 8.13%).
In the finest observation the fixed-drive crossing and upper-connected
patch discrepancies are 0.0062% and 0.0007%, respectively. Improving
the current response improves the circuits, but does not remove the
closed-patch field error or demonstrate dynamical energy closure.

For the same free rates let :math:`D=\|\dot b_{75}-\dot b_{63}\|^2`.
On the fixed drive this is :math:`1.780\times10^{-6}` of the
63-pattern squared magnetic norm. Integrating the summed poloidal
source change gives :math:`0.47256509D` and independent work on all
191 toroidal shells gives :math:`0.52743487D`. The old-rate/change
cross terms are :math:`-0.62897762D` and :math:`+0.62898905D`.
Thus the self-work sum agrees with the solve to :math:`4.5\times10^{-8}D`
and the measured mutual sum is :math:`1.15\times10^{-5}D` from the
Galerkin orthogonality value of zero. These are magnetic *rate*
identities at the switch, not a time-integrated Poynting balance.
:download:`Independent poloidal work of the change <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-63-and-75-free-all-current-tests-20261127-direct-increment-energy.npz>`;
:download:`same-rate shell work and wider FAC tests <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-63-and-75-free-all-current-tests-20261127-balance.npz>`.

:download:`75 freely re-solved rates and magnetic work <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-nine-FAC-K96-75-free-20261127.npz>`;
:download:`held-out geographic circuits <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-nine-FAC-K96-75-free-20261127-Faraday.npz>`;
:download:`Ampère patches on the same rates <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-nine-FAC-K96-75-free-20261127-matched-Ampere.npz>`.

Repeat the field-degree comparison with the 75 physical patterns as
well. At poloidal solve degrees 32, 48, 64, 80 and 96 the independent
100 km circuit gives **−60.95, −74.87, −76.20, −87.65 and −93.85 mV**.
The 500 km circuit gives +6.20, −5.35, −3.31, −5.07 and −6.30 mV.
Going from 63 to 75 current patterns improves the large 100 km error
at **each** of the five degrees. Raising the degree does not drive
the answer toward zero, and the tail above 96 is not bounded. The
independent degree-96 work reassembly reproduces all the 75-pattern
fixed-drive circuit/cutoff values to within 0.017 mV.

The toroidal *field observer* can also be refined without changing
these rates. Integrate its work on the coarse currents and every fine
contrast over all 191 shells using 128 instead of 96 meridional
intervals; keep the poloidal field fixed. On the 75-pattern fixed drive
the coarse-current projection of the 100 km circuit moves from −88.507
to −88.505 mV, and the full smooth projection from −82.543 to −82.552 mV.
Over every combination of the three drives the complete 7,405-test
work norm changes by **0.03–0.11%**. This is not a re-solve on the
finer field, nor a claim about pointwise magnetic circulation. It
separates the work of the resolved fields from the substantially
larger changes caused by releasing additional physical currents.

:download:`Twenty crossed current/field solves <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-nine-FAC-K96-75-free-20261127-poloidal-degree-solves.npz>`;
:download:`circuits on those solves <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-nine-FAC-K96-75-free-20261127-poloidal-degree-solves-Faraday.npz>`.
:download:`Direct coarse and fine test work at 128 intervals <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-complete-closed-current-norm-20261127-from-both-physical-fields-T128.npz>`;
:download:`finite-footprint projections on the same fields <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-footprint-equation-split-20261127-by-order-from-both-physical-fields-T128.npz>`.

**Do all twelve response fields need to be integrated separately?**
As a cost control, use their measured work to replay a smaller trial.
Combine the separate upper/FAC loads in the three proportions actually
present at the previous free equilibrium. Re-solve with all FACs free.
Use their resulting change in amplitude for three more response
directions and re-solve. Neither choice uses a circuit or knows the
final FAC amplitudes. Six responses give −367.12 rather than
−359.74 mV in the first block, and −99.54 rather than −93.83 mV in
the second, on the held-out 100 km footprint. Three alone give
−498.53 and −125.14 mV. Relative to the correction accessible to the
twelve fields, six leave at most **1.52% and 1.86% of its squared
magnetic norm** across all three-drive combinations. These are
measured finite-block comparisons, not bounds on any omitted physics
or a measured wall-clock speedup.

:download:`First block: three/six/twelve response comparison <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-63-free-driven-load-comparison-20261127.npz>`;
:download:`second block <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-driven-load-comparison-20261127.npz>`;
:download:`second-block geographic measurements <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-driven-load-comparison-20261127-Faraday.npz>`.

.. _igrf-paired-current-refinements:

**Two independent refinements of the 75-pattern switch.**
Start with the same nine free closed FACs, boundary drive and magnetic
operator. In one trial add three patterns for the response of the original
currents and sheets to the actual combined loads; in the other add three
current patterns built from charge-balanced FAC pairs, selected from
the unrepresented current work.
Re-solve all currents in each trial. No geographic circuit selected
the patterns or entered either solve. The resulting 78-dimensional
spaces are siblings; their dimensions alone do not order their errors.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/paired-current-refinements-20261127.png
   :alt: Adding induced currents improves the three circuits. Releasing three additional FACs without those responses worsens all three, including the 500 km held-out loop.

   Independent geographic circuits; the target is zero. Filled markers
   use poloidal and toroidal degree 208. Open markers change only the
   100 km toroidal observation degree to 384, where measured.
   The right panel uses the maximum over all normalized combinations
   of the three drives, not the maximum over the plotted footprints.
   “Same responses” releases the new FACs *and* retains the identical
   three induced-current patterns that were tested with nine FACs.
   “Retargeted responses” instead selects three patterns from the
   current equations after all twelve FACs have been released.
   “Both responses” keeps both sets and re-solves all 84 amplitudes.

On the fixed drive, at degree 208 in both components, the 100 km
voltage is **−123.71 mV** initially, **−63.72 mV** with the extra
responses and **−449.04 mV** with the extra FACs. The respective
500 km voltages are −6.30, −2.85 and −105.27 mV; the 250 km control
gives −14.49, −8.15 and −377.47 mV. On the finer 100 km observation
the three values are **−93.83, −33.95 and −418.75 mV**. The
extra-FAC change is −325.33 mV at degree 208 and −324.92 mV at 384:
the measured observation change does not explain it or bound the
unmeasured tail. The component-wise geographic rows reproduce the
independently transformed fields of the nine retained FACs to better
than :math:`1.7\times10^{-14}` in relative row norm.

**Which currents change the voltage?** For the extra-FAC solve,
apply the independent geographic voltage row to the signed *change*
in each group of current coefficients. At 100 km the contributions
are **+446.30 mV** from the original FACs and sheets, **−97.94 mV**
from the nine previously released FACs and **−673.69 mV** from the
three new ones. Their sum, −325.33 mV, is the change from −123.71
to −449.04 mV. At 500 km the same sum is +15.94 + 55.21 − 170.12
= −98.97 mV. These are direct signed field contributions, not an
approximate inverse's attribution. They establish incomplete
cancellation in this trial, not a new term in the boundary law.

The 250 km undriven current supplies a test *without an approximate
inverse*: on the released rates its current equation gives
**−371.209 mV**, while the native magnetic circuit gives **−371.201 mV**.
The parent values were −10.417 and −10.409 mV. Independently assemble
the new poloidal mutual work in both directions (test the fields on
the currents; test the currents on the Green fields) and re-solve.
The largest fixed-drive geographic voltage change across these assemblies
is **0.00005 mV**. Separate volume energy checks reproduce the twelve-FAC
poloidal and new three-FAC toroidal work blocks to relative Frobenius
differences of :math:`2.1\times10^{-15}` and :math:`3.4\times10^{-15}`.
Thus an undriven physical current equation left outside the reduced
trial fails on its own magnetic field. As a separate diagnostic, the
frozen original-current inverse assigns −410.81 mV of the finer
100 km voltage to original current imbalance; its −7.94 mV
remainder is **not** an error bound.

There is also a direct localization on the *held-out* 100 km footprint.
Project its current density onto the original smooth closed-current
family, then pair it with the individual current-equation residuals.
At the 75-pattern parent this gives −88.51 mV; after the release it
gives **−406.03 mV**, compared with −418.75 mV on the full geographic
circuit. The fixed-drive work norm on that whole original family
increases from 0.0591 to **0.6089 V per unit FAC density**. Fourier
orders 0–32 in traced apex longitude account for **99.4%** of its
squared value after release. Keeping nine FACs and refining only
their induced currents gives **0.0209** on the same test family;
its projected 100 km voltage is −28.28 mV, versus −33.95 mV on the
full geographic circuit.
This does not require an adjoint approximation or a sample close to
the separating sheet. It does not measure the additional current
family orthogonal to the original one.

The globally integrated squared magnetic *rate* norm changes by only
4.56 parts per million on this release. That scalar can look converged
while a local loop, which measures the signed sum of poloidal and
toroidal flux rates, changes by hundreds of millivolts.

Two independent controls distinguish this from errors in evaluating
the current sources. On all 416 radial nodes at poloidal degree 96,
change only the twelve FACs' source quadrature from 10/384 to 14/512.
Reconstruct the signed difference field itself. Over every linear
combination of the twelve, its magnetic norm is less than
:math:`9.5\times10^{-11}` of the corresponding refined field norm.
This controls the **poloidal source quadrature** at this truncation,
not the representation of the total field. Separately, on the exact
rates from the extra-FAC solve, refining only the observed toroidal
field to 96, 112 and 128 meridional intervals gives **6.66%, 5.39%
and 4.17%** for the fixed-drive closed-patch Ampère discrepancy.
At 128 the crossing and upper-connected patches give 0.0067% and
0.00065%. Ampère is not a substitute for the missing ribbon balance.
None of these switch measurements tests Poynting balance in time.

**Matched 81-pattern control.** Release the same three FACs *and*
retain the same three original-current responses that improved the
nine-FAC state. Recompute their mutual work and re-solve; none of
the twelve FAC amplitudes is fixed. The finer 100 km circuit changes
from −418.75 to **−350.86 mV**, the 500 km circuit from −105.27 to
**−92.42 mV**, and the 250 km control from −377.47 to **−379.33 mV**.
Increasing the dimension is not enough: responses measured for the
previous nine FACs do not adequately screen the newly released currents.
:download:`Matched source and response control <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-81-fixed-response-control-Faraday.npz>`.

**What changes when the original currents respond to the twelve free FACs?**
Select three induced-current patterns from the three imposed drives'
current-equation residuals, never from a circuit. With the twelve FAC
amplitudes temporarily held at their previous values, the finer 100 km
voltage changes from −418.75 to **+4.49 mV**. Freeing those same
amplitudes in the same trial gives **+123.99 mV**, not +4.49 mV.
The free values on the 250 km control and 500 km held-out loop are
**−187.53 and −49.60 mV**. The maximum over unit drives is 355.50 mV
on the finer 100 km loop and 686.47 mV at 500 km. On these rates the
fixed-drive closed-patch Ampère discrepancies at 96, 112 and 128
meridional intervals are 6.07%, 6.86% and 5.65%; they are not monotone.

There is a direct explanation for the difference between held and free.
Eliminate the original currents at each fixed vector of FAC amplitudes
:math:`y`. Write the remaining equations as :math:`S y=-g`; :math:`S`
is the magnetic self and mutual work after the original currents have
adjusted. Subscripts 0 and 1 denote the original and enlarged spaces.
The change obeys

.. math::

   S_1(y_1-y_0)=-(g_1-g_0)-(S_1-S_0)y_0.

On the finer 100 km circuit the first term gives **+0.066 mV** and
the second **+119.433 mV**. The imposed drive never changed. Three
independent FAC load combinations retain only 27.9%, 32.0% and 41.5%
of their previous effective magnetic work; the other nine do not
change to the displayed precision. Thus the newly accessible magnetic
response alters the FAC equilibrium. A small voltage at fixed FAC
does not validate it.

Two controls separate this effect from numerical readout. Re-solve
at poloidal degrees 32, 48, 64, 80 and 96, holding the toroidal solve
and the geographic observer fixed. The finer 100 km voltage is
−390 to −419 mV with 78 patterns, versus **+117 to +128 mV**
with the three retargeted responses. The change of sign survives
every tested degree. Accumulating physical current *increments* from
the saved parent instead of reconstructing that parent by cancellation
leaves the work and solved amplitudes bitwise identical; the largest
fixed-drive voltage change over all three states and four circuit
observations is **0.00025 mV**.

**Retain both sets of measured responses.** Cross work between the
two sets is known by testing the magnetic field of either set on the
other's currents. Re-solve with all twelve FACs and both sets free;
there is no circuit fit and no new quadrature is needed for this union.
The finer 100 km voltage changes sign again to **−124.62 mV**,
with **−139.49 mV** on the 250 km control and **−12.69 mV** at 500 km.
The respective worst-drive magnitudes are **157.31, 213.52 and
382.53 mV**. On the fixed drive the finer 100 km flux rates are
**+3.27103 V poloidal** and **−3.39565 V toroidal**; Faraday requires
their sum to vanish. At the five poloidal solve degrees the finer 100 km
values are −113.70, −130.24, −129.36, −122.91 and −124.64 mV when
work is reassembled degree by degree. Changing this cutoff does not
explain the sign reversal. On these same 84-pattern rates the closed
Ampère discrepancy is 5.27%, 6.72%, 5.72% at 96, 112, 128 intervals.
This is not uniform current or field convergence.

In this ordering the fixed-response parent gives −53.35 mV if its
FAC amplitudes stay fixed during the addition of the other responses.
The effective drive contributes only +0.006 mV to the subsequent
readjustment; the change in effective magnetic work contributes
−71.275 mV. Both orderings locate the change in the same part of the
equations without assuming that a loop residual decreases monotonically.

Is a free FAC direction simply invisible to the field? Compare its
effective work :math:`y^T S y` with the work of the **same twelve
FAC amplitudes with all original currents set to zero**. Both fields
are representable in this trial. In the 84-pattern solve the smallest
ratio ranges from 0.0207 to 0.0209 over the five poloidal degrees;
at degree 96 the largest is 0.534. Screening is strong, but no FAC
combination has zero magnetic work in this finite test. This is not
a resolution-independent lower bound for the continuum problem.

Reconstruct the summed poloidal source of the parent and the **change**
to the 84-pattern state before taking the Green integral. Their
independent volume and source work agree within
:math:`6.8\times10^{-15}` in relative energy for every mixture of
the six fields (three drives for the parent and three for the change).
The work in the re-solve agrees to **1.1 parts per million** on that
span, including its mutual terms. These are magnetic rate fields at
the switch, not yet a time-dependent energy balance.
:download:`Direct energy and mutual work of the increment <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-84-combined-responses-from-fixed-complete-current-field-poloidal-increment.npz>`.

A check before the shell Poisson gauge is imposed tests for a
spurious net current. Pair the total radial current load (volume,
sheet and all twelve FACs together) with the constant function on
the sphere, including the pole later used to fix the gauge. On
shells 0, 37, 95, 150 and 190 of the 191-shell rule, the signed sum
is below :math:`1.4\times10^{-12}` of the sum of absolute meridional
loads on each drive and their fixed combination. This is a global
charge test on those shells, not a test of local Ampère circulation.

When reusing a measured response, the old current coordinates belong
to the **target** trial, not the one used to select the response.
Reversing the order of combination tests that distinction; the two
constructions give finer 100 km values within 0.001 mV. The old
fixed-response 81-pattern solve was also reassembled from the individual
current equations: its three fixed-drive loops agree with the independent
source-work solve within 0.00005 mV.

On the 84-pattern rates, the 250 km undriven physical equation gives
**−138.899 mV**, its native magnetic circuit gives **−138.889 mV**
and the independent geographic circuit gives **−139.486 mV**.
On the original smooth current family the fixed-drive work norm
decreases from 0.6096 to **0.2510 V per unit FAC density**;
97.2% of its remaining square is at traced-longitude orders 0–32.
The projection of the held-out 100 km and 500 km loops onto those
equations gives **−92.59 and −11.19 mV**, versus −124.62 and
−12.69 mV on the full geographic circuits. Thus the reduced trial
misses resolved current equilibrium; the smooth-family projection
alone does not explain the full 100 km discrepancy.

There is a precise sense in which this is a current-space error on
the fixed magnetic discretization. Let :math:`X` be the solved rates,
:math:`v` this admissible undriven current, :math:`H` the magnetic
work form and :math:`r(v)` the measured equation defect (in the
normalization of that form). For the switch variational functional,

.. math::

   J(X+t v)-J(X)=t\,r(v)+\tfrac12 t^2 H(v,v).

Since :math:`r(v)\ne0` and the finite-footprint current has finite
self-work, one sign of a sufficiently small :math:`t` lowers this
functional. The reduced equilibrium is therefore not stationary in
the original physical current space. This argument neither fits the
control nor determines the error of the continuum model.

Which loads leave these original-current equations out of balance?
In the same trial, solve the original-current block separately for
the imposed drive and for each unit FAC load. Multiply the latter
responses by the twelve *free* amplitudes and add them: by linearity
this recovers the original-current residual, without using an
approximate inverse or a circuit in the solve. At 250 km the drive
contributes **+0.003 mV**; successive groups of three FACs contribute
**−0.129, −1.069, −7.629 and −130.075 mV**. Together they give
−138.899 mV. Thus it is mainly the missing induced current response
to the newest FACs on this control, not the imposed voltage by itself.
The answer depends on the footprint: in the original-family projection
at 100 km the last two groups contribute **−56.47 and −36.51 mV**
of −92.59 mV. This split tests physical work on the present rates;
it does not predict a new equilibrium by omitting any of the groups.

**Could the toroidal field mesh account for the discrepancy?** Hold
the 84-pattern physical rates, all currents, the poloidal field and
the 191-shell radial quadrature fixed. Reconstruct the toroidal
field with 128 instead of 96 meridional intervals, then test it on
every one of the 5,845 original currents and twelve free FACs.
At 250 km the original current equation changes from **−138.89924
to −138.89946 mV**; its native magnetic circuit changes from
−138.88867 to −138.88889 mV. At 100 km the native circuit changes
from −124.98676 to −125.00321 mV. Its projection onto the original
smooth current tests moves from −92.59484 to −92.59051 mV.
This field refinement does not remove the error on these currents.

The change in integrated toroidal self and mutual work is at most
0.52 parts per million over the three-drive span; it is 0.29 parts
per million on the fixed drive. Testing the change in the 84 trial
equations in the dual norm of the original magnetic work gives a
maximum of 0.00335% of the corresponding rate's magnetic norm.
These are fixed-rate comparisons, not a re-solve or a bound on a
local Faraday voltage after the currents readjust.
:download:`Full 96-to-128 toroidal field change on all currents and drives <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-84-combined-responses-from-fixed-K128-total-field-defect.npz>`.

**Is the closed-region Ampère error the same defect?** On those
same 84-pattern rates, compare the magnetic circulation around
44 closed-region patches with the transported current through them.
Normalize all signed differences by the largest absolute transported
current on those patches, not by a possibly small local current.
At 96, 112 and 128 meridional field intervals the peak error is
5.27%, 6.72% and 5.72%; the corresponding RMS is 2.64%, 2.72%
and 2.21%. Doubling the quadrature order along the edges from four
to eight moves any of these defects by less than 0.000005 percentage
points. More accurate edge integration is not the missing correction.
As a separate measure, take the Euclidean norm over all 44 patches
of the circulation error divided by the norm of their transported
currents for the *same* drive. The worst ratio over the three-drive
span decreases from **33.98% to 12.28% to 10.12%** at those field
resolutions. The whole set improves by this measure even though
the largest individual error on the fixed drive is nonmonotone.

Now hold the physical currents, radial shells and the same 44 contours
fixed, and vary one angular field control at a time. With 128 meridional
intervals, raising longitude quadrature from 288 to 480 points leaves
the peak at **5.716%**. Increasing the field's longitude order from 140
to 208 on the 480 points gives **5.733%**. In contrast, with the
original longitude order and quadrature, 192 meridional intervals give
a peak of **0.219%**, RMS **0.093%**, and a worst whole-set ratio over
all drives of **1.09%**. This isolates the main meridional field error
on these contours. It is a reconstruction from unchanged currents on
three audit spheres, not a new full-gap solve or a continuum bound.
:download:`Separately varied field and quadrature on the same currents <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-84-combined-responses-from-fixed-Ampere-independent-angular.npz>`.

Two further independent meridional meshes check whether 192 was a
fortunate choice. At 128, 160, 192 and 224 intervals the fixed-drive
peaks are **5.716%, 1.590%, 0.219% and 0.196%**. The worst whole-set
ratios over the three-drive span are **10.12%, 4.68%, 1.09% and
0.75%**. Individual signed patches can still differ by 0.298
percentage points between the last two meshes; the difference of the
peaks is not an error bound on every patch.
:download:`Both off-grid controls and all signed patches <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-84-combined-responses-from-fixed-Ampere-meridional-160-224.npz>`.

The worst patch at 128 intervals is on the first leg at
:math:`r=1.12\,R_E`, at apex longitude 39.25–46.98 degrees.
Its four edges in the traced physical geometry measure approximately
422, 409, 982 and 967 km; this is not a point probe at the sheet.
The adjacent apex-height bands 1.31–1.38 and 1.38–1.43 :math:`R_E`
give **−5.716% and +4.932%**. A separate circulation and source
integral around their union gives **−0.784%**. Across 16 such unions
the separate and combined source integrals agree within 0.000006
percentage points, and the circulations within 0.000009.
Cancellation on a larger patch does not validate its two parts.
On the worst patch the direct contribution to the discrepancy from
the newest three FACs is only **+0.014 percentage points**. This is
a decomposition of the field at fixed currents, not a claim that
these FACs do not induce other currents. In contrast, the large
250 km Faraday work defect is already present in an untested current
equation and barely changes when the toroidal field is refined.
:download:`Paired source flux and magnetic circulation on the same 84-pattern rates <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-84-combined-responses-from-fixed-Ampere.npz>`.

**Does the 250 km control stand alone?** Test the five original
bounded current pairs: the central one, two displaced in apex height
and two in traced longitude. All have zero applied work. On the fixed
drive the RMS of their five current-equation residuals is **397.95,
261.59 and 155.19 mV** on the 78-, retargeted 81- and combined
84-pattern solves. The 84-pattern values, in that order of positions,
are −138.90, +71.78, −225.40, +206.07 and −52.03 mV. The sign is
not uniform in either position or height.

Across *all* combinations of the three imposed drives the 84-to-81
RMS ratio ranges from 0.099 to 0.627 (generalized eigenvalues of
the two five-row work Grams, followed by a square root). That is a
genuine reduction on these five tests. The 81-to-78 comparison does
not have this property: one drive combination worsens by a factor
of 3.27. None of these statements establishes convergence on other
footprints or on a time history.

Independently integrate both magnetic components against 7,405 smooth
FAC test patterns on the actual 84-pattern rates. Relative to its
81-pattern parent (the free solve with responses selected before
the last FAC release), the coarse and orthogonal fine work norms
change from 0.610 and 0.182 to **0.251 and 0.162** V per unit FAC
density in traced apex measure. The combined norm changes from
**0.636 to 0.299**; over all drive mixtures its ratio lies between
0.410 and 0.512. This is convergence on these tests for this step,
not zero residual. The alternative 81-pattern parent with retargeted
responses has coarse and fine norms 0.417 and 0.160. Relative to that
parent the combined norm also falls for every drive mixture (ratios
0.595–0.728), while the fine part alone can worsen by 8.1%.
On the new rates the finest smooth projections
of the 100, 250 and 500 km test currents give **−82.47, −139.51 and
−10.98 mV**. Compare the full geographic circuits **−124.62,
−139.49 and −12.69 mV**. Thus the broad test explains almost all of
the fixed-drive 250 km residual, but leaves **−42.15 mV** at 100 km.
The projection uses the footprint density, never its measured voltage.
The projected 100 km test is itself an undriven closed current: its
−82.47 mV should also be zero. A better account of the other −42.15 mV
explains the measurement; it does not repair this imbalance in the solve.
:download:`All 7,405 smooth work tests <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-84-combined-responses-from-fixed-complete-current-field-all.npz>`;
:download:`projected and full physical circuits on the same rates <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-84-combined-responses-from-fixed-complete-current-field-footprints.npz>`.

The 100 km native poloidal contribution is 29.301 mV below its
48-cell, order-80 smooth projection. To identify why, sample the same
poloidal field on its 416 Green nodes along the actual traced legs.
Restore the exact apex profile while retaining longitude orders through
80: **+0.960 mV**. Restore the full longitude shape at that same
apex profile: **−30.263 mV**, of which −30.040 mV is already present
between orders 80 and 96. The direct result and the separately
integrated native perimeter differ by **+0.0016 mV** (perimeter
minus direct). Doubling support quadrature changes the direct result
by 0.030 mV; doubling longitude sampling from 384 to 768 changes the
band values by less than 0.000001 mV. These are signed differences
on a fixed drive, not a new solve. The longitude here labels traced
apices, not the geographic azimuth of the spherical harmonics; the
two spectral cutoffs cannot be equated. The missing longitude work has
one sign at the Green nodes: −18.558 mV accumulates between 1.30
and 1.45 :math:`R_E`, but only −0.066 mV above 1.475 :math:`R_E`.
This locates the *test integral*, not the origin of the coupled
current response. This time it is *longitude*, not
the apex profile as on one earlier solution, that limits the poloidal
projection of the 100 km test. Do not transfer this decomposition
to the toroidal contribution or infer it from density errors alone.
:download:`Physical-support and longitude-band work at all 416 nodes <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-84-combined-responses-from-fixed-complete-current-field-100km-physical-poloidal-bands.npz>`.

Complete the separation on the same rates: integrate the toroidal
field against the physical apex lobe on every contributing shell.
The stored real cosine and sine coefficients give its work at each
traced-longitude order. Its sum independently reproduces the native
toroidal perimeter within 0.000003 mV. The footprint itself has not
entered the free solve. Positive values below increase the signed
voltage on restoring a previously omitted contribution.

.. csv-table:: Where the difference at 100 km enters (84 free patterns, fixed drive, mV)
   :header: "Test or signed change", "Poloidal", "Toroidal", "Total"

   Smooth projected test at order 80, +3300.502, −3382.973, −82.471
   Restore physical apex profile at order 80, +0.960, −0.442, +0.519
   Restore longitude beyond 80, −30.263, −12.774, −43.036
   Full physical source test, +3271.200, −3396.188, −124.988
   Independent native perimeter, +3271.202, −3396.188, −124.987
   Independent geographic perimeter, +3271.027, −3395.651, −124.624

The finer traced-longitude structure therefore explains the dominant
difference between the smooth and physical *tests*. The geographic
and native totals differ by 0.362 mV; this is not a bound on either
field's absolute accuracy. Neither observer accounts for the
−82.471 mV already present in the undriven smooth current equation.
This diagnosis distinguishes a restriction of the test from the
still-unbalanced magnetic response; it does not clear the switch gate.
:download:`Complete signed budget and toroidal work at every order <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-84-combined-responses-from-fixed-complete-current-field-100km-physical-flux-budget.npz>`.

Why can a local voltage change so much when the integrated magnetic
work hardly moves? The 75-to-78 free FAC release is a nested solve.
The magnetic-rate increment is orthogonal in magnetic energy to the
old rate: its squared norm accounts for the difference of the two
squared norms to :math:`6\times10^{-16}` relative to the new norm
squared. The increment accounts for **4.56 parts per million** of
that total on the fixed drive (1.05–8.25 across unit drive mixtures).
Yet the independently observed 100 km voltage moves by about 325 mV.
The global energy identity tests the magnetic solve, not cancellation
of two signed fluxes through a particular footprint.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/five-original-pair-locations-20261127.png
   :alt: Five finite-current residuals at their traced apex positions for three re-solves; the 84-pattern magnitudes are lower at all five locations.

   Each marker locates a bounded current pair. Its label is the work
   integrated over that current, not a point sample of the electric
   field. The drive, locations and colour scale are the same throughout.

For these five currents the poloidal Green source work and the
volume energy agree within :math:`2.7\times10^{-15}` in relative
quadratic form. Testing the central current by a separate perimeter
integral reproduces its five poloidal mutual work terms to
:math:`1.8\times10^{-9}` in relative dual energy norm. This checks
the poloidal block, not the toroidal field or coupled solve.
:download:`Poloidal self, mutual and perimeter work on the common nodes <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-five-original-current-complement-20261127-poloidal.npz>`.

**What happens if the four neighbouring currents are freed?**
Give each its full poloidal and toroidal self and mutual work, including
coupling to all retained currents and sheets. Re-solve every amplitude,
including all twelve FACs, with no applied work on the five pairs.
Then free the centre separately.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/local-current-and-shell-checks-20261127.png
   :alt: Adding four neighbours reduces the central voltage, not the remote voltages. Refining the meridional field reduces the current-circulation error for all three states.

   Left: geographic measurements on the same fixed drive. The open
   circle marks the centre after its own current has entered the solve.
   Right: maximum over 44 closed patches, relative to the largest
   transported current there. The line follows the parent; the narrow
   shaded band spans all three states.

The four neighbours reduce the still-independent central error by
63%, from −139.49 to −51.34 mV; the maximum over normalized drives
falls from 213.52 to 90.37 mV. The central test is not a disguised
linear combination of its neighbours: after relaxing the parent
currents, **29.46%** of its squared magnetic norm remains orthogonal
to them. This fraction is 29.46% on each of the three parents.
Once the centre itself is free its work vanishes by
construction; its +0.09 mV fixed-drive geographic result is no longer
a validation pass (and the geographic maximum is still 9.47 mV).
The other two circuits remain independent, and neither improves
appreciably. They are geographically distinct tests, not just smaller
or larger versions of the central one: the 250 km pair is at apex
longitude **40.11°**, whereas both other pairs are at **263.56°**.
The 100 km pair also has a higher apex (1.45625 rather than
1.35 :math:`R_E`). This comparison tests spatial generalization,
not footprint width in isolation. Freeing neighbours on the separate
78- and 81-pattern parents gives the same pattern: their independent central results
move from −377.47 to −142.94 and −187.53 to −63.43 mV, respectively.
Thus the missing response on the 250 km footprint is at least
partly local; adding those five currents does not fix the general
switch. Source and volume self/mutual work of all five agree to a
relative Frobenius difference of :math:`3.9\times10^{-14}`.
:download:`Free current rates, coupling and full work on the 84-pattern parent <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-five-original-current-complement-20261127-on-84.npz>`;
:download:`independent geographic voltages for the three solves <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-five-original-current-complement-20261127-on-84-Faraday.npz>`.

On those same 84, 88 and 89 rates the actual, 96-interval field
gives peak closed-patch Ampère defects of 5.269%, 5.262% and 5.263%.
The 224-interval reconstruction gives **0.196%, 0.198% and 0.200%**,
respectively. It improves the shell measurement on all three states;
it does not cancel the independent 100 km Faraday voltage.
:download:`Field refinement on the parent and both localized re-solves <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-five-original-current-complement-20261127-on-84-full-meridional-Ampere.npz>`.

There are independent assemblies of the same 84-dimensional space.
The poloidal and toroidal mutual blocks agree to relative Frobenius
differences of :math:`1.3\times10^{-5}` and
:math:`6.8\times10^{-9}`. Reversing the order of assembly changes
the final fixed-drive voltages by less than **0.00013 mV** and the
complete natural-current residual by a relative
:math:`1.6\times10^{-9}`. Neither reassembly restores zero.

:download:`All 84 freely re-solved rates <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-84-combined-responses-from-fixed.npz>`;
:download:`all original and twelve FAC equations on those rates <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-84-combined-responses-from-fixed-current-equations.npz>`;
:download:`independent reciprocal assembly of their mutual work <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-84-combined-responses.npz>`;
:download:`effective FAC work on the 81-pattern trial <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-81-joint-effective-FAC-work.npz>`;
:download:`effective FAC work on the 84-pattern trial <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-84-combined-responses-from-fixed-effective-FAC-work.npz>`;
:download:`Faraday on those rates <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-84-combined-responses-from-fixed-Faraday.npz>`;
:download:`Ampère on those rates <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-84-combined-responses-from-fixed-Ampere.npz>`;
:download:`two current refinements crossed with five poloidal degrees <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-84-combined-responses-from-fixed-poloidal-degrees.npz>`;
:download:`geographic circuits on all twenty re-solves <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-84-combined-responses-from-fixed-poloidal-degrees-Faraday.npz>`;
:download:`matched 81-pattern individual-equation replay <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-81-fixed-responses-current-equations.npz>`.

.. _igrf-87-current-response:

**Can the missing current response be reduced away from the selected footprint?**
Add three responses to the residual of all 5,845 original current
equations on the 84-pattern state. Do not add a FAC, use a circuit to
choose a direction, or change either boundary law. Include the new
self and mutual magnetic work and re-solve all 87 patterns. The table
gives independent geographic voltages; all targets are zero. The last
two columns maximize the absolute voltage separately over the same
surface-RMS-normalized, three-dimensional space of drives.

.. csv-table:: Finite circuits after one global response step (mV)
   :header: "Circuit", "84 fixed drive", "87 fixed drive", "84 maximum", "87 maximum"

   100 km (P208/T384), −124.62, −60.64, 157.31, 76.61
   250 km (P208/T208), −139.49, −31.46, 213.52, 55.42
   500 km (P208/T208), −12.69, +8.66, 382.53, 98.01

These improvements persist when the magnetic field in the *solve*
changes. Independently build the poloidal magnetic work by harmonic
degree and repeat the free solves at five cutoffs. For the 87-pattern
100 km result, P80 → P96 gives −59.94 → −60.65 mV; at P96 the
84 → 87 source refinement changes it by +63.99 mV. This is a crossed
finite-resolution check, not a bound on the remaining harmonic tail.
Changing only the geographic toroidal *observer* from degree 208 to
384 at full solve resolution gives −96.85 → −60.64 mV instead. An
independent field-line evaluation gives −61.37 mV.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/resolved-current-versus-field-degree-20261127.png
   :alt: At all five solve degrees three global current responses reduce the signed mismatch at the 100 and 250 km footprints. The 500 km fixed-drive voltage lies closer to zero but still depends on degree.

   The two lines differ only in current space. Each marker is a free
   re-solve, not a re-evaluation of one set of rates. All panels use
   the same drive and vertical scale; zero is required by Faraday.

**The physical work and the ribbon test the same defect.** Contract
the independently projected five bounded FAC pairs with the three
new poloidal fields on all 416 source nodes; add the signed retained
and toroidal work. On the 250 km pair the new work is −32.622 mV,
versus −32.611 mV on the native circuit. Eliminate the original
currents at each fixed unit FAC load: the applied drive alone leaves
−0.011 mV; the first six, next three and last three FACs contribute
−0.284, −7.853 and −24.473 mV. These contributions sum to the
measured work. They are not independent fits. The last three
contributed −130.075 mV on the parent state.

This comparison need not assume the three drives sample every
source field. For a voltage row :math:`w` its largest magnitude
on a unit magnetic trial field is :math:`(wH^{-1}w^T)^{1/2}`.
On the full 87-pattern space, relative to this norm of the physical
250 km work, the native-minus-work row is **4.10 ppm**, and the
geographic-minus-work row is **1.87%**. Neither number is a bound
on relative voltage for a state where two large fields cancel.
For the unchanged twelve free FACs, weight each load by the true
magnetic energy after the original currents relax. Only 2.40% of
the summed old-inverse residual measure of those loads is orthogonal
to the three driven residuals. The *measured* fixed-FAC energy
reductions in the three affected, energy-normalized load combinations
are 6.16%, 7.72% and 8.82%. The old inverse chooses directions; it
is not the physical work.

The global change is distinct from adding nearby sources. Starting
at 87, release the four displaced bounded currents: the still
independent central voltage changes from −31.46 to −12.25 mV, but
the remote 100 km result only changes from −60.64 to −60.59 mV.
Releasing the centre itself gives +1.33 mV in geographic coordinates
and zero work by construction, not an independent validation.
For the 87-pattern fixed-drive currents the peak Ampère defect on 44
closed patches is 5.62% on the 96-interval mesh, 1.71% at 160,
0.241% at 192 and 0.217% at 224, on the three audit spheres. The
worst relative patch-vector norm over all drives at 224 is 0.768%.

On the reconstructed poloidal field at the 87-pattern rates, the
source and volume work differ by :math:`8.6\times10^{-16}` relative,
and by :math:`2.4\times10^{-8}` between reconstruction and assembly.
Independently integrating the 84 → 87 *change* gives 50.81%
poloidal and 49.19% toroidal contributions to its fixed-drive
squared magnetic norm. That whole change is just 1.84 ppm of the
87-pattern squared rate norm. Good energy agreement is therefore
entirely compatible with a sizable local voltage error. These tests
are still of a switch rate, not a steady or dynamic energy balance.

:download:`Free rates and physical magnetic work <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-87-driven-responses.npz>`;
:download:`independent geographic voltages <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-87-driven-responses-Faraday.npz>`;
:download:`20 crossed free solves <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-87-driven-responses-crossed-poloidal-degrees.npz>` and
:download:`their fixed-observer voltages <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-87-driven-responses-crossed-poloidal-degrees-Faraday.npz>`;
:download:`physical current-work and circuit rows <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-87-driven-responses-all-pattern-circuit-work-direct.npz>`;
:download:`conditional FAC-load energy check <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-87-driven-responses-conditioned-FAC-response.npz>`;
:download:`localized free re-solves <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-five-original-current-complement-20261127-on-87-direct-pairs.npz>` and
:download:`their independent geographic circuits <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-five-original-current-complement-20261127-on-87-direct-pairs-Faraday.npz>`;
:download:`nine Ampère observations <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-87-driven-responses-full-meridional-Ampere.npz>`;
:download:`independent poloidal work of the change <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-87-driven-responses-complete-current-field-poloidal-increment.npz>`.

.. _igrf-held-out-longitude-ring:

**Does the response improve away from the familiar ribbons?** Keep
the same 84 and 87 free rates. Use eight centres at fixed, equally
spaced longitudes in the traced apex coordinates, all at apex radius
1.35 Earth radii. The 250 km widths are calibrated on the leg-zero
ionospheric footprint. The familiar 40.1° control is replayed separately and
excluded from every eight-site statistic. No site contributes an
equation used to select the three added current directions.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/held-out-longitude-current-survey-20261127.png
   :alt: All eight finite-ribbon voltages move closer to zero on the fixed drive. The worst possible error in the three-drive span also falls at each site. The largest remaining mismatch is at 270 degrees.

   Each segment connects two current spaces at the same footprint;
   it does not interpolate between longitudes. The required voltage
   is zero. The right-hand panel uses a logarithmic voltage scale.

The fixed-drive RMS falls from **169.30 to 44.03 mV**; the worst
fixed-drive value falls from −362.99 to −104.05 mV. At the same 270°
site the worst unit-drive magnitude falls from 1,309.83 to 346.34 mV.
For an arbitrary but common mixture of the three drives, let
:math:`R` be the eight signed rows. The square roots of the generalized
eigenvalues of :math:`(R_{87}^{T}R_{87}, R_{84}^{T}R_{84})` are
0.182, 0.213 and 0.326. Thus the RMS improves for **every mixture**
on this ring, not necessarily at each site for each mixture. Neither
the eight sites nor the three drives cover the whole sphere or all
possible forcing.

Do not compare a voltage only to the much larger imposed upper drive.
At 270° the fixed-drive poloidal and toroidal voltages go from
(+1.200, −1.563) V to **(+1.423, −1.527) V**. The unmatched part is
23.2% and 6.81% of the larger local contribution, respectively.
Across the ring, normalizing the residual norm by
:math:`\sqrt{(\|P\|^2+\|T\|^2)/2}` gives **2.83% and 0.737%**
on this drive. That pooled measure gives more weight to the large
cancelling fields at 315°; it is not an upper bound at each site.

The observed residual is also present before the last band of geographic
poloidal harmonics. At 270°, keep the 87-pattern rates and the full toroidal
field unchanged. Limiting the poloidal observation to degrees 32, 48, 64,
80 and 96 gives **−114.08, −111.53, −112.79, −108.36 and −104.05 mV**.
Degrees 81–96 contribute +4.32 mV there and at most 4.54 mV in magnitude
at any of the eight sites on this drive. This tests the observation
on fixed rates, not five new equilibria. Nor does the last observed
band bound the tail above degree 96.

Splitting a *test density* is different from splitting the *sources of
the field*. At 270° the actual poloidal contributions from the original
currents (including sheets) and the twelve separately released FACs are
**−5.646 V and +7.069 V** on the 87-pattern state. Their sum is +1.423 V.
Over both states, all eight sites, the control and the three drive columns,
forming the FAC flux with the separately integrated source rows or with
the summed physical source spectrum changes it by less than
:math:`6\times10^{-13}` V. The toroidal flux is still needed for a total
source attribution. The :download:`signed source, radial and harmonic
contributions <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-87-driven-responses-independent-250km-ring-poloidal-source-and-degree.npz>` preserve those cancellations.

For a longer comparison, project the same eight test densities onto
the smooth FAC family on the archived 78, 81, 84 and 87 free states.
The twelve free FACs and magnetic field mesh are identical, and the
original-current trial columns are included exactly from one stage to
the next. Fixed-drive projected RMS values are **300.94, 263.94,
169.18 and 44.79 mV**, respectively. This is not uniform
convergence: at 270° the first step goes from −389.89 to −517.34 mV.
The eight-site RMS of some common drive mixtures also increases on
that first step (largest ratio 1.301); on the following two steps it
decreases for every mixture (largest ratios 0.665 and 0.334).
Full physical ribbon measurements, distinct from these smooth tests,
are reported above for the last two states only.

There are two distinct poloidal measurements: work on each signed
curved volume FAC, and flux through its ribbon. Their largest
fixed-drive difference is **0.023 mV** over the eight sites, the
control and both solutions. Raising the FAC integration order from
24 to 36 changes any poloidal rate pairing by less than
:math:`10^{-13}` V. At order 24 the nine-current poloidal source and
volume energy forms agree to a relative :math:`1.4\times10^{-15}`. These are not
independent checks of the toroidal field: in the joined shell space
its weak FAC load is also its ribbon flux functional.

At fixed current rates, refining just the whole-gap toroidal field from 96
to 128 meridional intervals shifts the 270° fixed-drive voltage by
+0.000068 mV, to −104.04750 mV. Across all eight sites the largest change
for any unit drive is 0.000768 mV. The fixed-drive ring RMS values still
round to 169.30 and 44.03 mV. This isolates one field error; it does not
re-solve the currents on the finer grid or bound the separate local Ampère
errors. See the :download:`fixed-rate field comparison <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-87-driven-responses-independent-250km-ring-K128-on-fixed-rates.npz>`.

The eight reserved currents and the control also give an energy-norm test.
Let :math:`G` be the magnetic Gram matrix of these nine physical currents,
including mutual terms, and :math:`r` their unmatched work. With all 191
shells, the source and volume forms of :math:`G` agree to relative
:math:`1.3\times10^{-15}` (poloidal) and :math:`1.94\times10^{-13}`
(toroidal). The projection :math:`r^T G^{-1}r` is a **lower bound** on
the missing squared magnetic rate norm in this discretization. On the fixed
drive it is :math:`4.08\times10^{-9}` (84 patterns) and
:math:`2.73\times10^{-10}` (87 patterns) of the respective solved squared
rate norms. The corresponding norm ratios are at least 63.9 and 16.5 ppm.
These are not upper bounds or trajectory energy balances. See the
:download:`nine-current work and magnetic Gram matrices <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-87-driven-responses-independent-250km-ring-FAC-work.npz>`.

The five previously measured currents near the control give another
useful scale comparison. Let :math:`S` be their physical magnetic
Gram after removing the 87 retained directions, and :math:`r` their
remaining current work in consistent units. Then
:math:`r^T S^{-1}r` is the squared norm of the correction they can
represent, a **lower** bound for any compatible enlarged solution.
It is just :math:`1.08\times10^{-10}` of the fixed-drive squared rate
norm. The actual five-current re-solve reproduces this prediction to
:math:`2.2\times10^{-13}` relative across the drive Gram. A small
energy difference cannot certify a small local voltage.

:download:`Prescribed footprints <../validation/igrf_interface_transmission_2026-10-24/eight-longitude-250km-closed-ribbons-20261127.npz>`;
:download:`signed ring voltages from both free rates <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-87-driven-responses-independent-250km-ring.npz>`;
:download:`direct FAC and volume integrals, order 24 <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-87-driven-responses-independent-250km-ring-FAC-work-P24.npz>`
and :download:`order 36 <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-87-driven-responses-independent-250km-ring-FAC-work-P36.npz>`;
:download:`all original and fine work equations <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-87-driven-responses-current-equations.npz>`.

**Which FAC shapes are still missing?** On the exact same rates,
measure work against all 7,405 smooth charge-balanced current tests.
On the fixed drive the coarse, orthogonal fine, and combined norms are
(0.2510, 0.1616, 0.2985) at 84 and (0.0620, 0.1658, 0.1770) at 87,
in V per unit FAC density in apex measure. The fine part alone grows
by 2.6%, and its direction changes by only 10.8°. Of its squared norm,
95.7% is in traced-longitude orders 0–32; it is not solely an
unresolved short-wavelength tail. Projecting the 270° test current
onto the full smooth family gives **−113.43 mV** compared with
**−104.05 mV** on the physical ribbon. Resolving the remaining details
of that footprint cannot turn its smooth work equation into zero.

The norm over all possible test densities does not say which part a
particular ribbon sees. Orthogonally split the smooth *test density*
into the full coarse space and its fine remainder in the same
:math:`du\,dv` measure. The longitude mean of each signed ribbon
is zero; nonzero phases include the unit-integral return. Both
components are paired with the same measured work field.
At 270° the coarse, fine and physical-minus-projected terms are
(−381.35, +8.92, +9.43) mV at 84 and **(−122.81, +9.38, +9.38) mV**
at 87. Across the eight sites at 87 their separate RMS values are
48.12, 4.69 and 6.44 mV. They are signed voltages and must be
added **before** taking the 44.03 mV total RMS. The coarse term has
the greatest magnitude at seven sites. Consequently the finer FACs
are motivated by the complete equations, not by a claim that they
alone can fix the largest ribbon mismatch.
Restricting the test's Fourier phases before the same pairing splits
the −122.81 mV coarse term at 270° into −23.42 mV (orders 0–8),
−94.54 mV (9–32), and −4.85 mV (33–80). These are traced-apex
longitude orders, not geographic spherical-harmonic degrees. The
dominant measured error is already present on resolved angular scales.

There is a simple way to select the next three FACs without any circuit
data. Write the density representing the full measured work as
:math:`f=c+Dh`, where :math:`c` is coarse and each column of :math:`D`
is a fine unit lobe minus a neighbouring coarse unit lobe. If
:math:`P_c` is the orthogonal density projection onto the coarse
family, then :math:`(I-P_c)Dh=(I-P_c)f`. The physical
charge-balanced pattern :math:`-Dh` therefore tests precisely the
missing direction modulo coarse currents. Include one for each of the
three drives. Unlike fitting an observed ribbon, this does not impose a
voltage measurement on the solution.

On the *unchanged* 87 rates the retained 12 FACs span 0.056% of the
squared fixed-drive fine residual. Three additional patterns selected
using only work on the local lobe differences span 56.4% with those
12 (51.5–68.0% over drive mixtures). The complete-work construction
spans 100% to numerical precision as expected; the net meridional
current per added pattern is below :math:`6.7\times10^{-16}` of its
peak unsigned phase integral. This is a check of the selected
**directions**, not a reduction of the voltage or a magnetic re-solve.
For the three new FAC fields the poloidal self block agrees with
independent volume integration to :math:`1.3\times10^{-15}` relative,
and the mutual block with the retained twelve to
:math:`2.2\times10^{-15}`. The original twelve-field block is
unchanged. These are field-assembly checks, not a solved voltage.
Refining the *source integration* alone (quadrature order 10 to 14 and
384 to 512 longitude samples) changes the poloidal magnetic field by at
most :math:`2.02\times10^{-11}` of the refined field norm over all
mixtures of the three new currents. The Green reconstruction stays fixed;
this does not measure error from missing current patterns. See the
:download:`source quadrature comparison <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-87-plus-three-paired-FACs-20261127-fine-complement-poloidal-source-quadrature-change.npz>`.

Re-solve the retained original-current and FAC amplitudes together;
then test all 5,845 original equations, including directions not
admitted by the re-solve. Compare with original-current equilibration alone.

.. _igrf-finer-fac-source-result:

**First free solve with the three finer FACs.** Keep the original-current
trial space from the 87-pattern solution, release the three physical
fine-work patterns, and re-solve all 90 amplitudes with the same upper
drives. The separately assembled source-side solution reproduces the
previous state's geographic voltages before release. After release the
fixed-drive 100 km voltage at geographic poloidal/toroidal degree 208/384
changes from **−60.64 to −180.88 mV**. At 208/208 it changes from
−96.85 to −216.34 mV: the deterioration is present at both cutoffs.
The 250 km control changes from −31.46 to −79.84 mV. At 500 km it changes
from +8.66 to −4.52 mV, but the worst normalized drive grows from 98.01
to 144.93 mV. The 100 km worst drive grows from 76.61 to 409.81 mV.

At 100 km the signed change is **+68.38 mV** from the original currents
and sheets, **−33.03 mV** from readjusting the retained twelve FACs and
**−155.59 mV** directly from the three new FACs. These fields were
measured by the fixed geographic observer. No circuit selected a source.
The deterioration is not a near-null duplicate of an old magnetic field.
With :math:`H` the 87-pattern magnetic Gram, :math:`B` its mutual
block with the three new fields, and :math:`C` their self/mutual Gram,
the eigenvalues of :math:`(C-B^T H^{-1}B,C)` range from 0.777 to 0.909.
Eliminating the 87 old amplitudes recovers the measured new amplitudes
to :math:`3\times10^{-13}` relative. The new toroidal source and volume
work agree to :math:`1.92\times10^{-14}` relative over all 191 shells.
None of these energy checks enforces Faraday on a held-out loop.
See the :download:`free magnetic solve <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-87-plus-three-paired-FACs-20261127-fine-complement-90-free-source-side.npz>` and the
:download:`independent geographic circuits <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-87-plus-three-paired-FACs-20261127-fine-complement-90-free-source-side-Faraday.npz>`.

**Same size, different currents.** Instead of adding the three finer
FACs, add three responses determined from the original current
equations; keep the twelve existing FACs free. On the same drive and
geographic observer the 100, 250 and 500 km signed voltages are then
**−42.37, −8.16 and −0.79 mV**. Their worst magnitudes over unit drives
are **56.37, 19.20 and 23.54 mV**, respectively. All three improve
compared with 87 patterns. Thus the degradation on the finer-FAC
branch is not an inevitable consequence of increasing the dimension.
Pooling the three widths equally, the fixed-drive RMS changes from
39.76 mV at 87 to 24.92 mV with extra original-current responses,
or to 114.18 mV with raw finer FACs. The former lowers this RMS
for *every* drive mixture (new/old ratio 0.255–0.741); the latter
can improve some mixtures and worsen others (0.635–10.078). These
are three control widths, not the held-out longitude ring.
:download:`Independent circuits after original-current refinement <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-90-driven-responses-Faraday.npz>`.

On these same 90-pattern rates the peak Ampère defect over 44 closed
patches is **5.68%** at 96 meridional field intervals, **1.76%** at
160 and **0.219%** at 224 (relative to peak transported current).
This is not monotone at intermediate 112/128 intervals; the rates
are held fixed throughout. Convergence of magnetic circulation on
these patches does not make the nonzero Faraday voltages disappear.
:download:`Patch current and circulation, same rates on six meshes <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-90-driven-responses-Ampere-meridional-through224.npz>`.

At the worst 250 km ring site (270° traced apex longitude), the earlier
84-to-87 improvement from −362.99 to −104.05 mV separates into
**+256.02 mV** from readjusting the twelve FACs and **+2.92 mV** from
the original currents and sheets together. These are changes of
physical source contributions, not a projection of the test ribbon.
The original-current contribution is total voltage less the measured
FAC field.
:download:`Source-resolved voltages on all nine circuits <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-87-plus-three-paired-FACs-20261127-fine-complement-independent-250km-source-voltages-84-to-87.npz>`.

**What is actually fine in the added FACs?** A fine lobe minus a
coarse lobe has zero integrated current, but this does not make it
orthogonal to coarse current densities. For the three raw patterns
the full coarse family contains **89.89–94.31%** of the squared
density over their entire span (**92.57%** on the fixed drive).
This percentage is in the physical source measure :math:`du\,dv`,
not a magnetic energy or a voltage. The quotient-space selection
determined a fine direction, not a unique physical representative.

Define its companion as the least-squares projection onto the already
available **charge-balanced coarse meridional currents** at each
longitude phase. Subtract it on the same traced IGRF lines. This
preserves the entire component orthogonal to the full coarse family
(relative difference below :math:`10^{-12}`) and leaves only
**0.26–0.49%** coarse density (**0.35%** on the fixed drive). The
small remainder is allowed: no independent longitude return current
was introduced. Inserting the companion back into the original
5,845 current coordinates recovers its spline amplitudes to
:math:`1.4\times10^{-16}` relative. Also pass each companion through
both actual field implementations on four spheres from 1.045 to
1.470 Earth radii. For every companion, the relative differences
are below :math:`2.8\times10^{-12}` in the geographic poloidal source
moments and :math:`3.0\times10^{-13}` in the toroidal loads. Thus the
old equations and the new self-work are using the same physical source
on these spheres. This identity is not a Faraday result.
The discriminating solves (i) release just the
balanced difference and (ii) release the raw FAC and its companion
independently. Both transform the upper forcing, self and mutual work
and observable fields together. Neither uses a measured voltage to
define a current.
:download:`Physical sources, density Grams and original-coordinate map <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-87-plus-three-paired-FACs-20261127-fine-complement-balanced-coarse-companion.npz>`.
:download:`Independent field-source replay by sphere and current <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-87-plus-three-paired-FACs-20261127-fine-complement-balanced-coarse-companion-physical-source-replay.npz>`.

The same independent geographic observer can also identify these parts
in the *actual* raw-FAC solution, before another re-solve. At 100 km
the −155.59 mV direct contribution separates as **−208.80 mV broad
and +53.21 mV fine**. At 250 km it is **−90.09 + 25.26 mV**, and
at 500 km **−67.46 + 31.89 mV**. On these three loops the broad part
sets the sign, not the unresolved meridional detail. This is a split
of the added physical field at fixed rates, not a prediction of the
new equilibrium. Its poloidal work gives a separate check: in units
of the raw FACs' poloidal self-work, broad and fine self-work are
1.1825 and 0.0705, with twice their mutual work −0.2530. They add
to one. The independent volume integral agrees with the full six-field
source Gram to :math:`1.1\times10^{-15}` relative.
:download:`Measured geographic contributions and signed poloidal work <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-87-plus-three-paired-FACs-20261127-fine-complement-balanced-coarse-companion-geographic-attribution.npz>`.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/broad-and-fine-fac-voltage-20261127.png
   :alt: At each circuit the broad and fine parts of the three new FACs give opposite voltages. The broad part is larger.

   Fixed upper drive; zero is the target for the complete field (left),
   not for either individual source contribution (right). The 250 km
   circuit is the central control; 100 and 500 km are remote circuits.

**The cancellation also occurs in the governing current equations.**
Independently assemble the 90-pattern solution by testing the field on
all 5,845 original currents and the 15 FACs. Its geographic voltages
agree with the reciprocal source-side solve to within **0.000046 mV**
on each of the three drive columns, far below the observed change.
Let :math:`r(t)` denote the signed work residual for test current
:math:`t`. Write the raw source as :math:`t_c+t_f`, where the
companion :math:`t_c` is a physical current in the original basis.
The individual equations therefore give :math:`r(t_c)` independently;
the fine test is :math:`r(t_f)=r(t_c+t_f)-r(t_c)`.

Pair each residual with the actually released FAC amplitudes. Use
:math:`\langle\Delta B,\Delta B\rangle`, the squared magnetic norm
of the 87-to-90 rate change, as the work unit. This pairing is
unchanged by rescaling a trial current and inversely rescaling its
amplitude. Both the broad and raw FACs have **exactly zero direct
work from the imposed upper gradient**; the response is inductive.
Before release, the fixed-drive work is **−1.000 raw = +0.016 broad
− 1.016 fine**.
After release it is **0.000 raw = +1.073 broad − 1.073 fine**.
The equal and opposite works persist for every drive mixture:
the broad fraction ranges from +1.068 to +1.124 on the released
solution. This is a cancellation between independent *test equations*,
not just between contributions to a measured voltage. The raw Galerkin
condition holds; the broad and fine conditions do not. Both are
already admissible under the same continuum boundary laws.
:download:`Individual current equations <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-87-plus-three-paired-FACs-20261127-fine-complement-90-free-current-equations.npz>`;
:download:`separate works, all drive cross terms and magnetic change <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-87-plus-three-paired-FACs-20261127-fine-complement-balanced-coarse-companion-separate-equation-work.npz>`.

The raw finer FACs also worsen the fixed-drive RMS over the **eight
reserved longitudes**, from **44.03 to 98.22 mV**. Seven sites worsen;
180° improves. At 270° the fixed drive changes from −104.05 to
−196.89 mV, even though the worst drive at that site improves from
346.34 to 200.09 mV. Across the eight sites, new/old RMS ranges from
0.591 to 5.529 over all drive mixtures. This is a re-solve followed by
independent ribbon observations, not a fit to any of the eight loops.
On the **same current rates**, the fixed-drive Ampère discrepancy over
44 closed patches changes from **5.84% to 1.77%, 0.256% and 0.228%**
at 96, 160, 192 and 224 meridional field intervals. Good magnetic
circulation convergence by itself does not imply closure of Faraday.
The 250 km compact FAC is also an original, undriven test current.
Its independently assembled equation changes from −32.62 to
**−81.28 mV**, close to the geographic circuit's −79.84 mV. In that
equation the response to the upper drive alone is −0.011 mV; the
newest three FAC loads contribute **−48.51 mV**, and the previous
group of three contributes −24.58 mV. These are the loads at the
*actual solved* amplitudes, including the responding original currents.
The equal-size original-current refinement shows the opposite change
on this *same test*: its work falls to **−9.51 mV**, compared with
−9.50 mV on the native circuit and −8.16 mV geographically. The
contribution from retained FACs 10–12 is only **−0.81 mV**, versus
−24.58 mV on the raw finer-FAC branch. FACs 7–9 still contribute
−8.34 mV. Thus the successful refinement improves the responding
original currents for a specific load, rather than imposing a voltage.
:download:`Original-current load decomposition on those rates <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-90-driven-responses-current-equations.npz>`.
:download:`Reserved ring on the raw-FAC rates <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-87-plus-three-paired-FACs-20261127-fine-complement-90-free-source-side-eight-longitude-ribbons.npz>`;
:download:`independent enclosed current and circulation <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-87-plus-three-paired-FACs-20261127-fine-complement-90-free-source-side-Ampere-on-solved-rates.npz>`.

.. _igrf-free-companion-result:

**Does freeing the broad and fine parts restore Faraday? No.** Change
the space of admissible currents, keep the same upper forcing and no
incremental lower electric field, and re-solve *all* amplitudes. The
three geographic voltages below are signed and must independently vanish.
Column order is the remote narrow circuit (100 km), control (250 km),
and remote wide circuit (500 km). The observer uses poloidal degree 208,
and toroidal degrees 384, 208 and 208, respectively, on every solution.

.. csv-table:: Two held-out circuits and one control, same upper drive (mV)
   :header: "Free current space", "100 km", "250 km", "500 km"

   "87: twelve retained FACs", −60.64, −31.46, +8.66
   "90: three more original-current responses", −42.37, −8.16, −0.79
   "90: three raw finer FACs", −180.88, −79.84, −4.52
   "93: three original responses and three raw finer FACs", −175.31, −58.24, −16.82
   "90: three balanced fine differences", +692.75, +460.70, "+1,020.68"
   "93: raw finer FACs and broad companions independently free", +392.87, +412.89, "+1,078.68"

The last two rows fail also on the native field representation: at
500 km its signed values are +1,022.8 and +1,080.8 mV. On the same
rates, the peak Ampère error on the 44 closed patches falls from
7.88% to 0.304% (balanced) and 7.65% to 0.301% (joint) when the
meridional field mesh is refined from 96 to 224. These are tests of
different physical identities. Ampère convergence cannot certify the
zero-ribbon-voltage requirement.

Why does the balanced solve deteriorate? Write the new source as the
raw FAC minus its broad companion. After allowing the 87 retained
amplitudes to adjust, its magnetic work Gram is only **3.70–8.48%**
of the raw FAC Gram at equal amplitudes (range over all three-source
mixtures). Yet the norm of its three residual test forces at the old
fixed-drive solution is **104%** of the raw force norm. The RMS size
of its three new amplitudes grows **11.46-fold** compared with the
raw solve. At 500 km the balanced solve's increase relative to 87
separates into **+55.2 mV** from the pre-existing original-space
responses, **−113.9 mV** from the retained twelve FACs, and **+1,070.7
mV** from the fine difference itself. No uncancelled broad companion
remains in that last calculation. The fine fields' small work does
not mean their resolved circuit voltages are small.

There are two independent checks on this interpretation. First use all
individual original-current equations to form the three broad test rows
and eliminate the 90 raw amplitudes. This predicts the direct joint
solution's amplitudes to :math:`8.7\times10^{-9}` relative. The source
and volume integrals of the new poloidal and toroidal six-field Grams
(including mutual work) agree to :math:`1.1\times10^{-15}` and
:math:`2.0\times10^{-14}` relative. Second, in the same 87-to-raw work
units used above, the balanced solve satisfies the fine equation
but still gives −2.125 on *both* raw and broad tests. The joint solve
satisfies each of the three fixed-drive tests within
:math:`8\times10^{-9}` work units. The failure on the remote circuits
therefore survives removing the coupling of the test equations. It
cannot be fixed by requiring that particular cancellation to vanish.

By contrast, the 90-pattern original-current refinement reduces the
fixed-drive RMS on the eight reserved longitudes from **44.03 to
8.98 mV**. Seven improve; 225° changes from +2.89 to +3.45 mV. The
worst fixed-drive magnitude drops from 104.05 to 16.50 mV and the
ring RMS improves for *every* drive mixture (new/old 0.173–0.563).
It is not zero, and it is not the response of the fifteen-FAC system.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/equal-size-current-solves-on-reserved-ribbons-20261127.png
   :alt: The original-current refinement brings seven signed voltages closer to zero; the finer FAC refinement worsens seven. Both are compared with the same 87-pattern baseline.

   Eight 250 km footprints chosen before either re-solve, excluding the
   represented control. Left: zero is the required signed voltage.
   Right: maximum magnitude over the same three-dimensional unit-drive
   space at each site; the maximizing drive need not be the fixed drive.

**Does the ring improvement survive a more accurate field observation?**
Reproject the original currents, separating sheets and released FACs
on the 84- and 87-pattern rates through geographic poloidal degree 128;
hold the toroidal field and rates fixed. On the eight reserved circuits
the fixed-drive RMS at degrees 96 and 128 is **169.30 and 169.26 mV**
for the 84-pattern state, **44.03 and 43.80 mV** for the 87-pattern state.
Every reserved site still improves between the two states. The worst
site remains at 270° traced apex longitude (−361.91 versus −102.66 mV).
The higher-degree RMS ratio is 0.186–0.325 over *all* drive mixtures.
On the fixed drive the largest individual field-observation change is
3.284 mV; the common degrees replay to within 0.00011 mV on all nine
footprints including the control. Thus the spatial improvement is not
an artifact of omitting degrees 97–128. This is a fixed-source
observation check on these two states, not an uncertainty budget
for the later fifteen-FAC solves.
:download:`Complete ring, by source and geographic degree <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-87-driven-responses-independent-250km-ring-physical-poloidal-L128.npz>`.

.. _igrf-free-neighbouring-currents:

**Is the missing current work local?** Free four original closed currents
around the 250 km control, displaced in traced apex radius or longitude.
Re-solve every amplitude on the same upper drive. The central current
and the two remote circuits are not fitted. A second re-solve releases
the central current too; its own equation is then a check on assembly,
not on the physics.

.. csv-table:: Signed voltages on the same drive; zero is required (mV)
   :header: "Parent and added currents", "250 km current work", "250 km geographic", "100 km geographic", "500 km geographic"

   "15 FACs, parent", −81.28, −79.84, −180.88, −4.52
   "15 FACs, four neighbours free", −17.23, −15.86, −181.31, −4.67
   "15 FACs, neighbours and centre free", 0.00, +1.53, −181.32, −4.57
   "12 FACs and original responses, parent", −9.51, −8.16, −42.37, −0.79
   "12 FACs, four neighbours free", −4.12, −2.76, −42.37, −0.83
   "12 FACs, neighbours and centre free", 0.00, +1.40, −42.37, −0.81
   "15 FACs and earlier original responses, parent", −59.88, −58.24, −175.31, −16.82
   "Same, four neighbours free", −7.55, −6.02, −175.77, −16.90
   "Same, neighbours and centre free", 0.00, +1.60, −175.77, −16.86

The four neighbours remove 79% of the central work defect on the
fifteen-FAC parent without fitting it. They do not improve the remote
100 km circuit on either parent. The defect is therefore locally
correctable, but releasing these currents is not a global remedy.
This is not a coincidence of the chosen drive: over *any* unit-RMS
combination of the three drives, freeing all five currents changes
the fifteen-FAC parent's remote 100 and 500 km voltages by at most
**0.443 and 0.294 mV**, respectively, versus up to **107.58 mV** at
the centre. These are norms of the signed *changes*, not differences
between two worst-case magnitudes. Independently, let :math:`r`
be the five missing current equations and :math:`S` their magnetic
work after allowing the parent currents to readjust. Then
:math:`r^T S^{-1}r` gives the squared magnetic norm of the correction.
It reproduces the directly re-solved change to within
:math:`1.1\times10^{-12}` relative. That squared correction is 84
times larger for the fifteen-FAC than the twelve-FAC parent on the
fixed drive (10.54–1149.80 times across all nonzero drive mixtures).
This concerns five missing equations at the switch, not the energy
balance of an evolving trajectory.

The last three rows use all fifteen FACs and the three original-current
responses selected *before* the last three FACs were released. A pure
original-current pattern still makes the same magnetic field. Its work
on a newly freed FAC can therefore be recovered by reciprocity. The
joined solve and the independent direct source-side assembly agree
within :math:`2\times10^{-10}` relative on each drive's original and
FAC current vectors and within **0.00007 mV** on the three geographic
circuits. Reciprocity used to supply a missing row is not itself an
independent check of that row. On the unchanged 93-pattern rates, the
worst closed-patch Ampère discrepancy falls from **5.91% to 0.23%**
as the observation is refined from 96 to 224 meridional intervals.
The two held-out remote circuits still fail; the central 250 km
footprint is a control, not a third held-out measurement.

Do the earlier three responses already cover the three selected from the
fifteen-FAC equations? Let :math:`v` be the drive mixture,
:math:`Wv` its later three-pattern response and :math:`r v` the
residual on all original current tests. After releasing the earlier
responses, the signed work :math:`-(Wv)^T r v` retains **41.16%** of
its former value on the fixed drive, and 32.92–60.30% across all
nonzero drive mixtures (extremes of the two symmetric quadratic forms).
Thus the later directions are not redundant. This tests the magnetic
equations; it does not predict the sign of a held-out voltage.
:download:`Independent circuit measurements <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-87-plus-three-paired-FACs-20261127-fine-complement-90-free-93-before-FAC-load-four-neighbours-and-centre-matched-field-Faraday.npz>`;
:download:`magnetic circulation and enclosed current on the same rates <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-87-plus-three-paired-FACs-20261127-fine-complement-90-free-93-before-FAC-load-matched-Ampere.npz>`.

.. _igrf-ring-response-limit:

**Which part of the ring error can these currents actually change?**
Exclude the represented central circuit. Direct source integration
replays the previous eight-circuit field within 0.00005 mV on the fixed
drive. With the three earlier original responses and fifteen free FACs,
the eight-circuit RMS is **70.48 mV**. Freeing the four neighbouring
currents brings it only to 68.58 mV, despite the large improvement at
the central control. The balanced-fine and independently free
raw/companion trials give 1045.71 and 1083.29 mV on the same ring;
their failure is not confined to the central longitude.

Let :math:`H` be the retained magnetic work, :math:`B` its measured
mutual work with the proposed patterns, and :math:`L,J` the measured
ring voltages for the retained and proposed patterns. The old equations
require :math:`H\,\delta x+B y=0` for *any* added amplitudes :math:`y`.
The ring can therefore change only by
:math:`D y=(J-LH^{-1}B)y`. The component of the original voltage
orthogonal to every column of :math:`D` survives, irrespective of the
new self work. This only diagnoses the trial space; no circuit is used
to choose a current or amplitude in the magnetic solve.

On the fixed drive this gives a lower bound of **36.59 mV RMS** for
the 93-to-96 addition. The corresponding combination of eight voltages
(weights of unit Euclidean norm) is insensitive to all three amplitudes; its
largest weights are +0.544 at 135° and −0.808 at 225° traced apex
longitude. On a completed 90-to-93 comparison the independently
reconstructed weighted RMS component is **26.27841 mV**, against
**26.27842 mV** from the bound (weighted voltage divided by
:math:`\sqrt{8}` in both cases). These are finite 250 km
footprints and the bound applies to the present field and work operators,
not to a continuum solution or another family of currents.
The completed 96-pattern solve measures this same invariant component
as **36.589265 mV**, although the full RMS is **150.86 mV**. No
nonzero mixture of the three prescribed drives improved on its parent
in the native eight-site RMS (new/previous ratios **1.35–2.27**).
As a cross-scale check, append the geographic 100 and 500 km rows
(:math:`P208/T384` and :math:`P208/T208`) to the same elimination.
Even allowing any amplitudes that make *both* remote voltages zero,
the minimum eight-circuit RMS is **57.38 mV**. This is a conditional
bound, not a magnetic solution fitted to those two measurements.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/held-out-ring-invariant-current-component-20261127.png
   :alt: Measured and invariant voltages on eight separate 250 km footprints; the invariant spatial component is largest at 135 and 225 degrees.

   Fixed drive, with the central control excluded. The hatched bars
   show a component of the eight-site pattern, not a lower bound at
   each individual site. Only its RMS bounds the attainable ring RMS.

:download:`Geographic current-to-voltage rows for this comparison <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-87-plus-three-paired-FACs-20261127-fine-complement-geographic-observer-L208-T384.npz>`;
:download:`Reserved ring on the 93-pattern solve <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-87-plus-three-paired-FACs-20261127-fine-complement-90-free-93-before-FAC-load-independent-source-row-ring.npz>`;
:download:`93-to-96 response space and invariant voltage <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-87-plus-three-paired-FACs-20261127-fine-complement-90-free-93-before-FAC-load-ring-limit-later.npz>`;
:download:`90-to-93 comparison <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-87-plus-three-paired-FACs-20261127-fine-complement-90-free-ring-limit-earlier.npz>`.

**What made the 96-pattern solve worse?** Keep the original currents
free and release different *physical* FAC amplitudes under the same
boundary law. The table gives fixed-drive RMS in mV on the same eight
ribbons. The 93-pattern control adds the later three original-current
responses directly to the 90-pattern parent; the 96-pattern solve adds
those same responses after admitting the earlier three. Neither set was
selected using the ring voltages.

=====================  ========  ======  ========  =======  ========
Original-current step  Previous  Held    First 12  Last 3   All 15
=====================  ========  ======  ========  =======  ========
90 to 93                98.22    29.53     29.45    60.23     61.21
93 to 96                70.48    13.05     13.04   137.99    150.86
=====================  ========  ======  ========  =======  ========

For each of the fifteen FAC amplitudes, minimize magnetic work over
the original currents. The resulting FAC work matrices before and
after adding the three original-current patterns differ by at most
rank three. Their three changed generalized eigenvalues in the
96-pattern solve are **0.03369, 0.04512 and 0.05525**; the other
twelve are one. For the fixed drive, the first of these accounts for
94.36% of the squared FAC-amplitude change in the parent's energy
metric. Both magnetic components contribute: at the same first-mode
FAC amplitude, poloidal/toroidal work changes from 0.2472/0.7528 to
0.0108/0.0228 (parent total = 1). This identifies the feedback in the
solved work operator; it does not show that the *physical* magnetic
work is this small. That requires reconstructing the six before/after
fields, including all mutual terms, on independently refined meshes.

An independent Ampère check on the free 96-pattern rates improves from
6.69% to 0.24% on the closed patches as the observing mesh goes from
96 to 224 panels (crossing: 0.0141% to 0.0008%; upper-connected:
0.0065% to 0.0001%). Agreement on enclosed current does not imply
agreement on the ribbon flux. Neither check is a time-history result.

The three fixed-mode voltage changes reproduce the measured change on
all eight sites to 0.00012 mV on the fixed drive. The first mode gives
90.6% of the signed projection onto the total change (not 90.6% at
each longitude). There is independent evidence of physical current
cancellation: on the 44 closed patches at the highest edge quadrature,
the norms of the net enclosed currents in these modes fall to 38.7%,
22.4% and 21.0% of their parent values at the same FAC amplitudes.
These finite-area current ratios are not estimates of a volume energy.

**Are the circuits asking for the same thing as the magnetic equations?**
At the switch a lower-to-lower test FAC has zero imposed electrical
work. Measure its poloidal magnetic work directly on its two traced FAC
legs, against every current pattern, using the same radial Green field.
Compare with an independent integral over the curved ribbon. The
toroidal contribution is the same weak load in both calculations, not
an independent second measurement. On the 96-pattern fixed drive the
largest work/perimeter difference at any reserved site is **0.0242 mV**.
Over *all* linear combinations of the eight tests and the 96 retained
patterns, the normalized work/perimeter difference has operator norm
:math:`9.54\times10^{-7}` (each space normalized by its magnetic energy).
Thus confusing poloidal source work with ribbon flux does not explain
the 150.86 mV at this resolution.

Let :math:`G` be the independently measured volume-energy Gram of the
eight held-out currents, :math:`H` the solved work, and :math:`B` their
mutual work measured on the curved FACs. The test currents *outside*
the trial space have Gram :math:`S=G-BH^{-1}B^T`. With 96 patterns,
all generalized eigenvalues of :math:`(S,G)` are positive, from **0.748
to 0.99988**; seven exceed 0.97. The three original currents added to
the earlier 93-pattern space remove **at most 0.054%** of the remaining
test energy in any linear combination. Poor coverage does not require
a large voltage, but it explains how the retained magnetic equations
can be satisfied without closing these circuits. It is not evidence for
a contradiction in the boundary law.

On the fixed drive the current-work RMS at 90, 93 (earlier responses),
93 (later responses), and 96 patterns is **98.215, 70.481, 61.214 and
150.859 mV**. Including the retained equations, the tests require a
correction of **at least 38.0, 26.3, 23.2 and 57.4 ppm** of the respective
solved magnetic-rate norms. These are lower bounds on a global norm,
not estimates of the full error or a tolerance on local voltages.
No test current or observed voltage was included in any of these solves.

:download:`96-pattern source-work and field-space check <../validation/igrf_interface_transmission_2026-10-24/eight-ribbon-source-work-in-trial-96-20261127.npz>`;
:download:`earlier 93-pattern comparison <../validation/igrf_interface_transmission_2026-10-24/eight-ribbon-source-work-in-trial-93-early-20261127.npz>`;
:download:`later 93-pattern comparison <../validation/igrf_interface_transmission_2026-10-24/eight-ribbon-source-work-in-trial-93-later-20261127.npz>`;
:download:`90-pattern parent <../validation/igrf_interface_transmission_2026-10-24/eight-ribbon-source-work-in-trial-90-20261127.npz>`.

**Outside the reduced solve, or outside the available current space?**
Project the physical current density of each reserved footprint onto
the existing apex splines and Fourier orders through 80. Keep the
integrated current of each lobe, including its longitude return.
Apply these test coefficients to the individual original current
equations. Optionally project the remaining density onto the fifteen
released FACs after removing their broad spline components. Neither
projection uses voltages; the applied boundary work is exactly zero
on both sets of currents.

.. csv-table:: Fixed-drive RMS over eight held-out 250 km sites (mV)
   :header: "Free trial", "Physical FAC work", "Periodic FAC work", "Difference", "Periodic + 15 FACs", "Difference"

   90,          98.21, 101.85, 7.78,  98.28, 6.40
   93 earlier,  70.48,  72.61, 7.68,  69.61, 6.33
   93 later,    61.21,  64.52, 7.55,  61.09, 6.25
   96,         150.86, 150.49, 5.72, 148.41, 6.66

Each difference is the RMS of the **signed site-by-site difference**,
not a difference of RMS values. At 96 patterns the periodic contribution
accounts for 99.68% of the projection onto the actual voltage vector.
As a separate implementation check, integrating the same periodic
test density against the reconstructed work density at 87 patterns
reproduces the individual-equation calculation to **0.00011 mV** on
all three drives. The remainder is not established to be outside all
5,845 original currents: the two projections do not use all families.
In particular, none of these fixed-rate decompositions predicts the
remaining voltage *after* re-equilibration.

The agreement is not a cancellation between poorly represented
poloidal and toroidal fields. At 96 patterns their physical work on
the unprojected circuits is 6.017 and 5.951 V RMS, respectively.
Projecting the test currents changes their signed contributions by
**4.46 and 1.47 mV RMS**, respectively, versus 150.86 mV for the
physical Faraday discrepancy. Poloidal work is integrated on the
curved FAC legs; the toroidal contribution uses the same weak load
as its circulation. Their signed sum separately replays the physical
voltages. :download:`96-pattern work split by field component
<../validation/igrf_interface_transmission_2026-10-24/eight-ribbon-source-work-in-trial-96-20261127-available-current-equations-components.npz>`.

:download:`Projected physical currents <../validation/igrf_interface_transmission_2026-10-24/eight-ribbon-charge-preserving-test-projections-20261127.npz>`;
:download:`independent work-density calculation <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-87-driven-responses-independent-smooth-footprint-geometry-check.npz>`;
:download:`90 <../validation/igrf_interface_transmission_2026-10-24/eight-ribbon-source-work-in-trial-90-20261127-available-current-equations.npz>`,
:download:`earlier 93 <../validation/igrf_interface_transmission_2026-10-24/eight-ribbon-source-work-in-trial-93-early-20261127-available-current-equations.npz>`,
:download:`later 93 <../validation/igrf_interface_transmission_2026-10-24/eight-ribbon-source-work-in-trial-93-later-20261127-available-current-equations.npz>`,
:download:`96 current-equation work <../validation/igrf_interface_transmission_2026-10-24/eight-ribbon-source-work-in-trial-96-20261127-available-current-equations.npz>`.

The next three original-current directions, selected by independent
unit FAC loads, cannot exhaust this discrepancy on their own. Relaxing
the retained 96 equations for any three new amplitudes leaves a component
of the eight-site voltage orthogonal to all three voltage changes:
**42.29 mV RMS** on this drive. This is a lower bound for the next
99-pattern solve at the *native observer resolution*, not for a larger
space or for the continuous model.
:download:`Three-response voltage bound <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-87-plus-three-paired-FACs-20261127-fine-complement-90-free-96-before-and-after-FAC-load-ring-limit-unit-FACs.npz>`.

The actual 99-pattern re-solve gives **141.991 mV** by perimeter
and **141.991 mV** by curved-current work; the largest discrepancy
between the instruments is 0.0242 mV. The part of the voltage that
these directions can change falls from 144.81 to 135.55 mV RMS:
only 12.4% of its squared norm is removed. On these same free rates
the independent circulation error on the 44 closed patches falls
from 6.74% to 0.239% on field meshes of 96 to 224 panels (crossing:
0.0141% to 0.00083%; upper-connected: 0.0065% to 0.000056%). Current
conservation at finite footprints and ribbon induction are different
checks: improvement in circulation does not close the electric circuit.
:download:`99-pattern physical work and field-space check <../validation/igrf_interface_transmission_2026-10-24/eight-ribbon-source-work-in-trial-99-20261127.npz>`;
:download:`99-pattern fluxes <../validation/igrf_interface_transmission_2026-10-24/fifteen-FAC-boundary-load-split-20261127-99-free-independent-source-row-ring.npz>`;
:download:`same-state Ampère refinement <../validation/igrf_interface_transmission_2026-10-24/fifteen-FAC-boundary-load-split-20261127-99-free-matched-Ampere.npz>`.

An alternative search step uses the complete periodic closed-current
block. For each of the three prescribed drives, restrict the prior
magnetic matrix to its 3,541 periodic FAC coordinates and solve there
for a response to the *actual current-equation residual*. Its other
current rates are exactly zero. This selects test-independent trial
directions; only the common physical magnetic work can set their
amplitudes. With these three directions the corresponding floor is
62.03 mV. With both sets of directions it is 10.32 mV. None is a
prediction of the re-solved voltage.
:download:`Periodic current directions <../validation/igrf_interface_transmission_2026-10-24/all-periodic-closed-FAC-response-at-96-20261127.npz>`;
:download:`joint six-direction bound <../validation/igrf_interface_transmission_2026-10-24/all-periodic-closed-FAC-response-at-96-20261127-with-unit-responses-native-ring-limit.npz>`.

**Which directions actually help?** Re-solving with the three periodic
responses gives **81.88 mV RMS**, without fitting the eight circuits.
The part their fields can change falls from 137.52 to 53.45 mV RMS:
84.9% of *that part's squared voltage* is removed. The orthogonal
62.03 mV component remains. Six sites improve and two worsen. The
largest voltage over all sites and all normalized combinations of the
three drives falls from 0.618 to 0.546 V. Holding the released FAC
amplitudes fixed would give a more flattering 48.93 mV; it would no
longer satisfy their magnetic equations. On the 100 km geographic
circuit the fixed-drive voltage improves from −288.55 to −183.84 mV
(poloidal degree 208, toroidal degree 384); the 500 km circuit worsens
from −25.60 to −42.76 mV (both degrees 208). These are improvements
in specific resolved observables, not uniform convergence.

:download:`Periodic-response magnetic solve <../validation/igrf_interface_transmission_2026-10-24/closed-periodic-block-at-96-20261127-99-free.npz>`;
:download:`eight reserved circuits <../validation/igrf_interface_transmission_2026-10-24/closed-periodic-block-at-96-20261127-99-free-independent-source-row-ring.npz>`;
:download:`geographic field checks <../validation/igrf_interface_transmission_2026-10-24/closed-periodic-block-at-96-20261127-99-free-Faraday.npz>`.

With both response families the fixed-drive RMS is **80.57 mV**,
not the 10.32 mV representability floor. The magnetic equations, not
a voltage fit, select the amplitudes. Over all sites and unit-drive
combinations the maximum falls to **0.420 V**. The 100 km voltage is
−212.79 mV, worse than with the periodic directions alone. On these
same 102-pattern rates, increasing the shell observation from 96 to
224 panels reduces the worst closed-patch Ampère error from 7.39%
to 0.253% (crossing: 0.0147% to 0.00086%; cap: 0.00648% to
0.00005%, normalized by the largest enclosed current in each class).
:download:`Joint magnetic solve <../validation/igrf_interface_transmission_2026-10-24/closed-periodic-block-at-96-20261127-102-free.npz>`,
:download:`eight-site voltages <../validation/igrf_interface_transmission_2026-10-24/closed-periodic-block-at-96-20261127-102-free-independent-source-row-ring.npz>` and
:download:`joint Ampère check <../validation/igrf_interface_transmission_2026-10-24/closed-periodic-block-at-96-20261127-102-free-matched-Ampere.npz>`.

Two controls distinguish different explanations. First, hold the six
physical mode fields fixed as *sources*, then independently increase
the poloidal degree and toroidal mesh. At fixed FAC amplitudes a
minimum-energy field is orthogonal to every permitted original-current
variation, hence to the field removed by readjustment. Test that
orthogonality and the energy ratios with volume integrals, keeping
source-work integrals separate. Second, keep the native field rule
fixed and add the original-current response to each of the three new
unit FAC loads separately. This does not add an external drive or fit
a ribbon. The additional holdout ring is fixed in advance at 22.5°,
67.5°, …, 337.5° traced apex longitude, with the same 250 km footprint.
Neither the prior ring nor a small work residual substitutes for this
out-of-sample check.

Before obtaining any field observation on this interleaved ring, the
96-pattern periodic-current equations predict **114.48 mV RMS** on
the fixed drive (**113.97 mV** including the fifteen FACs). The
signed values on the individual sites, for all three drives, have
been frozen. This is a prediction for the projected test currents,
not a second measured Faraday residual.
:download:`Blind work prediction on the interleaved ring <../validation/igrf_interface_transmission_2026-10-24/interleaved-eight-250km-IGRF-ribbons-20261127-blind-96-current-equations.npz>`.

**Unblinding:** the native field measures **118.27 mV RMS**. The RMS
of the signed site-by-site prediction errors is **6.71 mV** (poloidal:
5.05; toroidal: 1.94). An independent geographic toroidal field at
degree 208 gives **117.61 mV RMS**, within **6.00 mV RMS** of the
signed prediction. The same three drive columns, original current
rates and all fifteen FAC amplitudes are checked against the frozen
prediction before comparing the fields. On the 99-pattern *unit-load*
rates the native staggered value is 102.24 mV, versus a periodic
current-work estimate of 98.62 mV (6.73 mV signed difference).
These are distinct from the 81.88 mV on the original ring of the
99-pattern *distributed-load* solve.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/current-responses-and-blind-Faraday-20261127.png
   :alt: Unfitted current responses improve six original sites but do not close every loop; predictions on eight interleaved sites lie close to the independently measured flux.

   Left: signed flux on the first eight reserved circuits; both
   99-pattern spaces extend the same 96-pattern state. Right:
   current-equation prediction and native field on eight different
   circuits. The dashed line is equality, not a fitted trend.

:download:`Frozen prediction against the measured field <../validation/igrf_interface_transmission_2026-10-24/interleaved-eight-250km-IGRF-ribbons-20261127-blind-96-components-unblinded.npz>`;
:download:`99-pattern comparison <../validation/igrf_interface_transmission_2026-10-24/interleaved-eight-250km-IGRF-ribbons-20261127-99-current-equations-field-comparison.npz>`.

**How broad is the missing current work?** At 512 uniformly spaced
traced apex longitudes, set the lobe width in kilometres at each lower
footprint; the widths in flux coordinates are *not* held fixed. On
the 96-pattern rates, the projected periodic-current RMS is 156.89,
153.30 and 138.72 mV at 100, 250 and 500 km, respectively. Each
changes by less than 0.001 mV when using alternate sites. At 250 km
the part due to the projected density **outside** the original
lobe's apex interval is 0.97 mV RMS. Integrating the exact compact
lobe against the reconstructed smooth work density changes the total
by only 0.0018 mV. These calculations test the smooth current space;
they do not replace independent measurements of the unprojected fields.

Across the *entire* smooth current space, measure work on FAC density
per unit apex-coordinate measure :math:`du\,dv` with its
:math:`L^2` dual norm, not with a sum of squared solver coordinates.
The squared norm fractions at orders through 8, 16 and 32 are **54.2%,
76.6% and 96.1%** on the fixed drive. A complete coarse subspace
with six apex cells and orders through eight contains **47.11%**;
its 67 physical source patterns are independent of the drive and
have exactly zero applied upper-boundary work. This motivates a
direct re-solve in a complete coarse family, not an angular filter
on the existing solutions. Once its mutual and self work are assembled,
vary the maximum order from zero to eight, with and without the
meridional redistributions, always re-solving the retained currents.
Compare the actual held-out flux, the unbalanced work on the complete
coarse family, and the energy distance to that family's full solution.
Only the energy distance must decrease under nested refinement;
neither monotone ribbon voltages nor a vanishing held-out voltage
follow simply from enforcing more equations.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/resolved-periodic-Faraday-work-96-20261127.png
   :alt: The smooth-current work varies across 512 longitudes and agrees with eight independently integrated fluxes; most unresolved work is at low Fourier orders.

   Top: one 250 km ring on the free 96-pattern rates. Bottom: the norm
   of the work functional on all available smooth closed FACs, not a
   Fourier transform of the top curve or a fraction of magnetic energy.

:download:`Complete coarse current coordinates <../validation/igrf_interface_transmission_2026-10-24/complete-six-apex-cells-m8-20261127-currents.npz>`;
:download:`250 km projected ring and compact-support control <../validation/igrf_interface_transmission_2026-10-24/periodic-IGRF-survey-512-250km-20261127-current-equations-90-to-96-apex-support.npz>`;
:download:`100 km <../validation/igrf_interface_transmission_2026-10-24/periodic-IGRF-survey-512-100km-20261127-current-equations-90-to-96.npz>` and
:download:`500 km <../validation/igrf_interface_transmission_2026-10-24/periodic-IGRF-survey-512-500km-20261127-current-equations-90-to-96.npz>` surveys.

.. _igrf-periodic-work-on-free-rates:

Where the residual lives after re-solving
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use exactly the free rates of each switch solve. Measure the magnetic
flux rate on the curved 250 km test ribbons (the applied voltage on
these closed tubes is zero). Separately, project those test currents
onto the 3,541 smooth closed FACs and evaluate their **original**
magnetic equations, not the smaller equations satisfied by the solve.
No measured voltage enters either choice of trial currents.

.. list-table:: Fixed drive; voltages in mV RMS
   :header-rows: 1

   * - Free patterns
     - Physical flux, 8 sites
     - Smooth equations, same 8
     - Signed difference, RMS
     - Smooth equations, 512 sites
   * - 99 (distributed responses)
     - 81.88
     - 78.34
     - 6.19
     - 82.78
   * - 102 (both response families)
     - 80.57
     - 76.96
     - 6.15
     - 81.17

The last column varies the footprint longitude, not the source basis.
It is not 512 independent field measurements. For the 102-pattern
state the primary poloidal and toroidal contributions are **5.990
and 5.962 V RMS**, while their signed sum is **0.08057 V RMS**.
There is no percentage error relative to the zero target. The residual
is 0.67% of the *sum of the two component norms*, which gives a physical
scale for the cancellation without defining a validation tolerance.
The poloidal and toroidal signed differences on the eight
physical circuits are 4.78 and 2.17 mV RMS respectively. Most of the
observed voltage is present in current equations that the reduced
solve did not enforce; it is not created by the footprint projection.

One can locate that work without choosing any circuit at all. Let
:math:`r` be the true current-equation residual on the fixed drive,
:math:`W` the 67 preselected coarse source columns, and :math:`G`
their density Gram matrix in :math:`du\,dv`. In voltage units the
squared norm on these columns is
:math:`(W^T r)^T G^{-1}(W^T r)`. Divide by the corresponding squared
dual norm on the full smooth family. This gives **47.11%** at 96,
**47.67%** for the unit-load 99, **53.09%** for the distributed-load
99 and **52.23%** at 102. For comparison, all meridional profiles
through longitude order eight account for **61.08%** at 102. The
finite-footprint problem is not restricted to unresolved sheet
structure. These are fractions of *unbalanced current work*, not
magnetic energies or predicted reductions in a ribbon voltage.

The conclusion does not depend on picking the displayed drive.
Over **every linear combination of the three prescribed drives**
on the 102-pattern state, the coarse squared-work fraction ranges
from **40.63% to 57.96%** (generalized eigenvalues of the two
physical density-work Grams). The signed voltage prediction from
the periodic equations differs from the eight independently
measured voltages by **2.16% to 12.51%** of their vector norm across
that same drive span; at 99 distributed patterns the range is
1.76% to 9.36%. These bounds are for this ring and these drives,
not for other geometries, for time histories or for individual sites.

Roundoff in the small solve can be separated from accuracy of its
magnetic entries. The 102-pattern energy matrix, scaled to unit
diagonal, has condition number :math:`8.3\times10^7`. Re-solve the
saved poloidal and toroidal matrices at 50 decimal digits; observe
the **change** in rates with the independent field rows. Mirroring
the lower triangle as in Cholesky changes the fixed-drive voltage by
only :math:`1.92\times10^{-8}` mV RMS. Using both stored triangles
changes it by :math:`3.52\times10^{-7}` mV RMS. Neither can explain
80.57 mV. This does not improve or certify the magnetic integrals
used to make those entries.
:download:`High-precision rate and voltage differences <../validation/igrf_interface_transmission_2026-10-24/free-102-dense-precision-control-20261203.npz>`;
:download:`inputs and executable replay <../validation/igrf_interface_transmission_2026-10-24/free-102-dense-precision-control-20261203.json>`.

The coarse work also contributes to the actual test functional. On
the 102-pattern state, decompose its *projected* 512-site ring into
work on the coarse family, the other meridional profiles at orders
0–8, and all higher orders. Their RMS voltages are **61.22, 3.43
and 54.85 mV**. Their signed values add at each site; their RMS
values do not. The last two together give 54.98 mV RMS on this state.
This is not a floor for a re-solve: the other currents can readjust.
On the eight staggered sites the total projected voltage is 47.13 mV
RMS, versus 76.96 mV on the primary eight. These are predictions
on different physical circuits, not a quadrature error estimate.
To repeat the split, run ``footprint_current_work.py coarse-ring-work``
with the saved survey, its footprint geometry and the coarse family.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/broad-and-complementary-current-work-102-20261203.png
   :alt: Independent flux measurements follow the projected voltage at eight longitudes. Broad and complementary current work reinforce at some longitudes and cancel at others.

   The same free 102-pattern rate and the same fixed drive in both
   panels. The 67 broad currents define a test space here, not 67
   additional equations already enforced on this state.

:download:`True current work versus physical flux, 99 patterns <../validation/igrf_interface_transmission_2026-10-24/closed-periodic-block-at-96-20261127-99-true-ribbon-work-available-current-equations.npz>`;
:download:`102 patterns <../validation/igrf_interface_transmission_2026-10-24/closed-periodic-block-at-96-20261127-102-true-ribbon-work-available-current-equations.npz>`;
:download:`512-site survey and smooth density-work Grams on all four states <../validation/igrf_interface_transmission_2026-10-24/periodic-IGRF-survey-512-250km-96-to-102-20261202.npz>`;
:download:`coarse and complementary signed voltages, all sites and drives <../validation/igrf_interface_transmission_2026-10-24/coarse-FAC-share-of-resolved-rings-96-to-102-20261202.npz>`.

.. _igrf-broad-current-resolve:

**Re-solve with all 67 broad currents.** Keep the boundary drive,
the magnetic field rule and the eight 250 km footprints fixed.
Let all retained currents readjust. The extra six directions in
the second row comprise three unit-FAC responses and three responses
from the distributed closed-current equations. Neither set was
constructed from any of the measured circuit voltages.

.. csv-table:: Held-out Faraday at the switch, fixed drive (mV RMS; target zero)
   :header: "Current space", "Before", "After adding 67", "Signed sitewise change"

   96 → 163,150.86,165.06,108.82
   102 → 169,80.57,79.48,56.78

The six targeted directions help independently of the chosen drive.
If :math:`V` maps the three drive amplitudes to eight voltages,
the square roots of the extreme generalized eigenvalues of
:math:`(V_1^T V_1,V_0^T V_0)` bound the ratio of the new and old
RMS over **every** drive combination. The ratios range from 0.26 to
0.89 on adding the six directions to 96, and 0.32 to 0.83 on adding
them to 163. In contrast, adding the 67 broad directions alone gives
0.77–1.33 starting from 96 and 0.79–1.32 starting from 102. These
statements are specific to these footprints and this three-drive
space. On the fixed drive, four sites improve and four worsen from
102 to 169.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/broad-current-refinement-250km-20261203.png
   :alt: With six targeted responses the eight-site error is smaller at all nine broad-current orders. The 102- and 169-pattern voltages have similar RMS but some individual voltages reverse sign.

   Each order is a new free solve, not a filter on a fixed field.
   The magnetic energy distance to the final trial decreases as the
   space grows; the independent voltage at a circuit need not.

On the same 169-pattern rate, Ampère compares circulation with volume
**and** sheet current on 96 distinct contours, each measured at two
edge quadrature orders. Relative to the largest net current anywhere
in the test, the largest defect is 0.0396% on the native field and
0.00136% on a refined shell field. That normalization hides the weaker
closed currents. Relative to the largest net current among the 44
wholly closed contours, their largest defect is **7.52%, 1.71%,
0.270% and 0.258%** at shell orders 96, 160, 192 and 224, respectively
(higher edge quadrature). All four measurements use the same solved
currents: this is convergence of the Ampère observation, not a re-solve
with higher-order fields. It does not establish Faraday or a
time-integrated energy balance.
:download:`Signed voltages on all four states, all-drive bounds and replay <../validation/igrf_interface_transmission_2026-10-24/complete-six-apex-cells-m8-20261127-held-out-decision-20261203.json>`;
:download:`comparison arrays <../validation/igrf_interface_transmission_2026-10-24/complete-six-apex-cells-m8-20261127-held-out-decision-20261203.npz>`;
:download:`163: nested rates, fluxes and work distances <../validation/igrf_interface_transmission_2026-10-24/complete-six-apex-cells-m8-20261127-163-free-nested-current-refinement.npz>`;
:download:`169: same comparison <../validation/igrf_interface_transmission_2026-10-24/complete-six-apex-cells-m8-20261127-169-free-nested-current-refinement.npz>`;
:download:`169: independent Ampère controls <../validation/igrf_interface_transmission_2026-10-24/complete-six-apex-cells-m8-20261127-169-free-matched-Ampere.npz>`.

As a separate check, integrate the magnetic work of the two signed
FAC legs on each curved IGRF ribbon, instead of measuring its
poloidal flux at the perimeter. The two methods share the toroidal
term. On the eight held-out footprints their **signed sitewise
differences** are 0.0123 mV RMS at 163 patterns and 0.0127 mV at
169; the respective curved-current residuals themselves are
165.05 and 79.48 mV RMS. Thus the discrepancy survives a change of
poloidal measurement on the actual new rates. It is not explained by
mistaking a perimeter observable for the work of these test currents.
This checks the native reconstructed field, not its continuum limit.
In that field, orthogonally removing the 169 trial currents leaves
63–90% of the squared magnetic norm of any combination of the eight
test currents. A small error on the trial equations therefore need not
imply a small test voltage. These fractions describe *test currents*,
not a 63–90% error in the solved magnetic field.
:download:`163: curved work, perimeter flux and test Gram <../validation/igrf_interface_transmission_2026-10-24/complete-six-apex-cells-m8-20261127-163-free-curved-ribbon-work-20261203.npz>`;
:download:`169: same comparison <../validation/igrf_interface_transmission_2026-10-24/complete-six-apex-cells-m8-20261127-169-free-curved-ribbon-work-20261203.npz>`.

Is work assembled inconsistently *within* the trial? For each of the
96-, unit-load 99-, distributed 99- and 102-pattern cases, construct
the entire retained operator again by summing the measured individual
current equations. Re-solve it **without symmetrizing**, keeping the
drive and circuit observations fixed. The signed voltages change by
0.0195, 0.0227, 0.0151 and 0.0135 mV RMS respectively on the fixed
drive. On the 102-pattern space the change is below 0.038% of the
original voltage-vector norm for every combination of the three
drives. This excludes disagreement between these assembly routes as
the main source of the 80.57 mV residual. They still share a magnetic
field discretization. A check made only on a solved rate cannot supply
this whole-operator bound.
:download:`102: work substitutions and circuit changes <../validation/igrf_interface_transmission_2026-10-24/closed-periodic-block-at-96-20261127-102-free-retained-work-at-ring-20261203.npz>`;
:download:`inputs and executable comparison <../validation/igrf_interface_transmission_2026-10-24/closed-periodic-block-at-96-20261127-102-free-retained-work-at-ring-20261203.json>`.

**Which currents carry the remaining voltage?** Independently test
the new rates on all 5,860 individual current equations, and then
project the *test-current density* of each circuit onto the available
smooth closed currents. No measured circuit voltage enters this
projection. On the 169-pattern rate, the 67 newly enforced currents
contribute less than :math:`10^{-9}` mV at every one of 512 sampled
longitudes on the fixed drive. The other meridional shapes at orders
0–8 contribute 4.26 mV RMS, and orders 9–80 contribute 59.32 mV RMS;
these are **signed** contributions, not additive RMS errors.
Orders 9–32 alone account for 75.1% of the remaining squared work
in the density norm, not in magnetic energy.

On the eight independently measured sites, the smooth currents predict
163.14 and 74.52 mV RMS on the 163- and 169-pattern rates respectively.
Against the physical magnetic fluxes, their signed differences are
5.74 and 6.18 mV RMS. Correcting the independently measured work on
the *retained patterns* with the native magnetic matrix moves the
same voltages by just 0.0185 and 0.0140 mV RMS. This last calculation
applies the measured defect at the free rates; it is not a full
alternate operator re-solve. The largest error on these circuits
comes from the current space. The smaller discrepancy between the
physical and projected footprints still needs a separate error budget.

On the second ring, offset by half the site spacing, the 169-pattern
prediction is 37.79 mV, the physical result is 40.84 mV, and the
signed disagreement is 7.44 mV RMS. On this ring the worst relative
disagreement across the three-drive span is 32%; do not interpret the
fixed-drive result as uniform accuracy. Across all 16 sites the
102-to-169 change in the physical voltages is 54.71 mV RMS, while the
predicted **change** differs by only 0.031 mV RMS. The work of the
other smooth currents tracks the effect of broad-current refinement
much better than it predicts the absolute voltage. Checking only
changes would conceal the remaining 6–7 mV error on each total rate.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/complete-six-apex-cells-m8-20261127-solved-rates-20261203-resolved-FAC-work-102-to-169-20261203.png
   :alt: Independent flux rates follow the signed sum of the smooth-current work. After the re-solve the broad-current work vanishes, but distinct signed peaks remain at resolved apex longitudes.

   Same fixed drive and eight independent, 250 km footprints on the
   102- and 169-pattern rates. The curves are predictions on 512
   longitudes, not 512 independent magnetic observations. In the lower
   panel the complementary and total curves coincide.

:download:`Work split on all 512 longitudes and four free states <../validation/igrf_interface_transmission_2026-10-24/complete-six-apex-cells-m8-20261127-solved-rates-20261203-512-ring-coarse-work.npz>`;
:download:`current-family work by Fourier order <../validation/igrf_interface_transmission_2026-10-24/complete-six-apex-cells-m8-20261127-solved-rates-20261203-512-ring.npz>`;
:download:`169: independently observed and predicted primary voltages <../validation/igrf_interface_transmission_2026-10-24/complete-six-apex-cells-m8-20261127-169-free-projected-work-on-free-rate-primary-versus-field.npz>`;
:download:`169: the held-out offset ring <../validation/igrf_interface_transmission_2026-10-24/complete-six-apex-cells-m8-20261127-169-free-projected-work-on-free-rate-staggered-versus-field.npz>`;
:download:`102: offset ring with the same physical observer <../validation/igrf_interface_transmission_2026-10-24/closed-periodic-block-at-96-20261127-102-free-staggered-physical-ring-20261203.npz>`.

**What can three more driven current patterns fix?** Use the measured
work on all 3,541 smooth closed FACs to generate one response per
drive with the existing restricted magnetic preconditioner. No circuit
is used to select a current. For the 169-pattern parent, let :math:`H`
be its magnetic Gram, :math:`B` the parent/new mutual work, and
:math:`R_o,R_n` the field rows on the independent circuits. If
:math:`y` are the three new amplitudes, retaining the parent equations
requires :math:`H\,\delta x=-By`. The change in the observed voltage
therefore lies in the columns of

.. math::

   D = R_n - R_o H^{-1} B .

Stack both rings **before** projecting: their circuits share the same
amplitudes. On the fixed drive, the joint parent RMS is 63.19 mV.
The part of that voltage vector orthogonal to all three columns is
**35.33 mV RMS**. This is a lower bound on the 172-pattern result
in this discrete field, not its predicted voltage. It holds even for
amplitudes chosen to minimize circuit voltage instead of obeying
the new equations. The corresponding component of the smooth-current
prediction is 33.11 mV RMS; its signed difference from the physical
component is 5.74 mV RMS. Thus the limited response space, not just
the difference between a physical and a projected footprint, prevents
three new amplitudes from making these circuits Faraday-consistent.

The three voltage-change columns are independent. Comparing the Gram
of the unreachable voltages with that of the parent voltages, the
joint lower bound ranges from 6.85% to 67.46% of the parent RMS
over all drive combinations (55.92% on the fixed drive). On the
offset ring alone there is a drive for which 99.89% is unreachable:
even freely fitting the three amplitudes could hardly improve that
particular voltage norm. This is about the span of these three
current responses, not the existence of a continuum solution.

The mutual work of the previously added 67 currents is measured
against the three new Green fields on their original radial nodes.
There is no need to restore 67 full Green fields. On the earlier
99-to-102 case this route, including a free re-solve, reproduces the
direct-column ring voltages to :math:`6.85\times10^{-5}` mV RMS.
The boundary work and toroidal matrix are unchanged in that check.
:download:`Joint 16-site voltage subspace and orthogonal residual <../validation/igrf_interface_transmission_2026-10-24/closed-work-at-169-20261203-three-response-limit-both-rings.npz>`;
:download:`checked source and replay inputs <../validation/igrf_interface_transmission_2026-10-24/closed-work-at-169-20261203-three-response-limit-both-rings.json>`;
:download:`102: independent control of the reciprocal assembly <../validation/igrf_interface_transmission_2026-10-24/closed-periodic-block-at-96-20261127-102-reciprocal-source-rate-control-20261203-primary-ring.npz>`.

**The actual 172-pattern re-solve.** All currents readjust to the
same boundary drive. The held-out rows act on the resulting physical
currents, not on the voltage-minimizing choice of three amplitudes.

.. csv-table:: Independent voltage at the switch (mV RMS, target zero)
   :header: "250 km circuits", "169 patterns", "172 patterns", "Sites improved on fixed drive", "New/old RMS across all drives"

   Primary eight,79.48,60.89,6/8,0.379–0.783
   Offset eight,40.84,30.48,5/8,0.485–1.138
   All sixteen,63.19,48.15,11/16,0.472–0.781

The two-ring change computed from the three **solved** amplitudes
differs from the new flux measurements by 0.00035 mV RMS. The
component predicted not to change differs by 0.00032 mV RMS. Thus
the joint improvement is real over the whole drive span, but it is
not monotone site by site or on every offset-ring drive. Repeated
fitting, rescaling or more accurate integration of these same three
amplitudes cannot remove the missing component on this field.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/closed-work-at-169-20261203-172-free-two-ring-physical-check.png
   :alt: Signed before and after voltages on all 16 circuits. The largest remaining voltage is at 270 degrees.

   The primary and offset sites alternate at 22.5° spacing.
   The zero line is the physical target. At 270° the residual rises
   from +66.6 to +121.6 mV even as the joint RMS falls.

That one longitude contributes **39.9% of the squared residual**
over the 16 sites. Is the increase caused by letting the 15 extra
localized FAC pairs change amplitude? Holding them at the parent
values while re-solving the other currents already gives +110.3 mV
there. Releasing them adds another +11.3 mV, including the response
of the other currents. The corresponding release changes the
16-site vector by 3.80 mV RMS, compared with 32.66 mV when the other
currents first readjust. The held case is a diagnostic, not a
proposed boundary condition or an equilibrium.
:download:`Primary ring, parent/held/free <../validation/igrf_interface_transmission_2026-10-24/closed-work-at-169-20261203-172-free-primary-ring.npz>`;
:download:`offset ring, same states <../validation/igrf_interface_transmission_2026-10-24/closed-work-at-169-20261203-172-free-staggered-ring.npz>`.

Which readjustment matters? Freeze the indicated parent amplitudes
at their actual 169-pattern values. For free coordinates :math:`f`
and frozen coordinates :math:`c`, solve
:math:`H_{ff}x_f=-U_f-H_{fc}x_c` before observing the field.

.. csv-table:: Conditional tests on the same fixed drive (mV)
   :header: "Amplitudes allowed to readjust", "16-site RMS", "Signed at 270°"

   Three new only,41.31,+40.53
   Three new and 67 broad,41.30,+40.46
   Three new and first 102,51.21,+141.67
   All except the six responses added to 96,50.13,+44.91
   All free,48.15,+121.61

The spike is an interaction with the earlier responses. Holding
those six fixed improves this one site but **worsens the joint RMS**.
Dropping those equations is not a remedy. These changes are specific
to the stated trial subspaces, not unique contributions to the field
from individual physical sources.
:download:`Reduced work matrix, field rows, frozen sets and signed results <../validation/igrf_interface_transmission_2026-10-24/closed-work-at-169-20261203-172-free-conditional-current-changes.npz>`;
:download:`source and inputs for the conditional solves <../validation/igrf_interface_transmission_2026-10-24/closed-work-at-169-20261203-172-free-conditional-current-changes.json>`.

The sign reversal can also be accounted for **within the free solve**.
Group the six earlier responses and three new ones into
:math:`z=(e,y)`; call the other 163 coordinates :math:`o`.
For changes from the parent solution, eliminate :math:`o` from
the work equations and the physical flux rows together:

.. math::

   S = H_{zz}-H_{zo}H_{oo}^{-1}H_{oz}, \qquad
   D = R_z-R_o H_{oo}^{-1}H_{oz}, \qquad
   \delta e = -S_{ee}^{-1}S_{ey}y .

At 270° the new currents give :math:`D_y y=-27.91` mV but the
earlier responses give :math:`D_e\delta e=+82.92` mV. Starting
from +66.60 mV this predicts +121.61 mV. Unlike the frozen tests,
both terms use the **same** new amplitudes, and both include the
readjustment of the other 163 currents. The two terms reproduce the
16-site change to 0.00036 mV RMS. The canonical correlations between
the two groups after eliminating the rest are 0.396–0.455 (square
roots of the generalized eigenvalues of
:math:`(S_{ye}S_{ee}^{-1}S_{ey},S_{yy})`). Thus this interaction
does not require nearly coincident magnetic fields. It explains the
increase at this site, not the full remaining voltage.

An independent test of the **3,541 smooth closed-current equations**
does not need the individual open-line and sheet test rows. Sum
the fields of *all* currents first. Integrate the poloidal field on
the closed lines at 416 radial nodes and combine with the toroidal
work on the same rates. On the parent this reproduces the earlier
poloidal work on the smooth family to a relative norm of
1.69 × 10⁻⁹. The smooth-current work norm after re-solving is
0.489–0.670 of its previous value over all three-drive combinations.
Orders 9–32 still account for 74.0% of the squared density-work
norm on the fixed drive. The projected tests predict +116.21 mV
at 270°, compared with the independent +121.61 mV. Over both rings
they predict 44.86 mV RMS, versus 48.15 mV measured, with a signed
sitewise difference of 7.00 mV RMS. This tests the smooth family
only; it does not assert that the other current equations balance.

Refining the poloidal **test** integration from 16 to 20 meridional
points per panel and 384 to 480 apex longitudes changes the joint
prediction by less than :math:`2\times10^{-10}` mV RMS on each rate.
Neither the magnetic field nor its sources were refined in this
comparison. Thus a denser test quadrature is not the remedy for
the 7 mV discrepancy. The finite representation of the footprint
and the field reconstruction still require separate controls.
:download:`Both quadratures, individual current work and signed voltage predictions <../validation/igrf_interface_transmission_2026-10-24/closed-work-at-169-20261203-172-free-independent-smooth-test.npz>`;
:download:`measured source and replay inputs <../validation/igrf_interface_transmission_2026-10-24/closed-work-at-169-20261203-172-free-independent-smooth-test.json>`.

On the same free rates the largest Ampère defect among the 44 closed
contours, relative to their peak net current, is 7.70%, 1.71%, 0.260%
and 0.260% at shell orders 96, 160, 192 and 224 (higher edge
quadrature). The last change is small; this is an observation of
current circulation, not a zero Faraday voltage.
:download:`169 and 172 signed voltages, predicted and independently measured <../validation/igrf_interface_transmission_2026-10-24/closed-work-at-169-20261203-172-free-two-ring-physical-check.npz>`;
:download:`inputs and executed observation code <../validation/igrf_interface_transmission_2026-10-24/closed-work-at-169-20261203-172-free-two-ring-physical-check.json>`;
:download:`current and circulation, by contour and field resolution <../validation/igrf_interface_transmission_2026-10-24/closed-work-at-169-20261203-172-free-matched-Ampere.npz>`.

To check magnetic work separately, sum the physical FAC and sheet
source spectra at the radial nodes, then reconstruct one poloidal field
per drive. For the 172-pattern fixed drive the reconstructed source
work and volume integral agree to roundoff; both differ from the
solve's poloidal work by **6.90 × 10⁻⁸** relative. Evaluate the change
in currents directly as well: its self work differs from the solve by
1.20 × 10⁻⁷ and its mutual work with the parent by 1.27 × 10⁻⁵
relative. The latter term is negative and is not obtained by
subtracting two large total energies. This compares the full
current-generated poloidal fields in the chosen discretization; it
does not test the toroidal contribution or a time-integrated energy
balance.
:download:`Source, volume and matrix work on the parent and change <../validation/igrf_interface_transmission_2026-10-24/closed-work-at-169-20261203-172-free-physical-poloidal-energy.npz>`.

For these re-solves there is no need to store 67 separate Green
fields just to test three physical driving cases. At each original
radial node sum the source spectra with the **solved** coefficients,
apply the same radial Green operator, then test its field against
every individual current. The older fields and every mutual term
still contribute. On the unit-load 99-pattern control, applying
``current_krylov.py field --at-rates`` in this order gives the same
Green dual at all 416 nodes and 9,408 harmonics to relative
:math:`2.8\times10^{-16}`; the source and volume work agree with the
congruence of the full work matrices to :math:`1.7\times10^{-15}`.
This is a linearity check, not a bound on magnetic spatial error.
:download:`Green field and current weights on the 99-pattern rate <../validation/igrf_interface_transmission_2026-10-24/fifteen-FAC-boundary-load-split-20261127-at-solved-rates-20261203-P.json>`.

The circuit comparison accepts the resulting poloidal and toroidal
work on the free rate directly. On the same 99-pattern control, it
reproduces the full-operator prediction to within
:math:`1.3\times10^{-10}` mV at every primary and staggered site,
on each of the three drive columns. Against the independently
observed fields the smooth-current predictions still differ by
**5.65 and 6.73 mV RMS**, respectively, on the fixed drive. The first
comparison validates the cheaper calculation; the second measures a
physical discrepancy that the cheaper calculation must preserve.
:download:`99-pattern primary ring, same-rate comparison <../validation/igrf_interface_transmission_2026-10-24/fifteen-FAC-boundary-load-split-20261127-99-free-source-first-forecast-20261203-primary-versus-field.npz>`;
:download:`staggered ring <../validation/igrf_interface_transmission_2026-10-24/fifteen-FAC-boundary-load-split-20261127-99-free-source-first-forecast-20261203-staggered-versus-field.npz>`.

There is also a direct, *unprojected* field-resolution control on the
same 96-pattern rates. Keeping the toroidal field and the currents
fixed, adding poloidal degrees 97–128 changes the held-out signed
voltages by **0.68 mV RMS** and moves their total RMS from 150.86 to
150.72 mV. This rules out that particular band as the main explanation;
it is not an error bound for all higher degrees or for a changed solve.
:download:`Native and extended poloidal fields on the actual rates <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-87-plus-three-paired-FACs-20261127-fine-complement-90-free-96-before-and-after-FAC-load-ring-poloidal-L128.npz>`.

.. _igrf-172-current-replay:

Errors in the retained work equations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Reconstruct the poloidal field of the **total** free rate and test
it on all 5,860 individual currents, including the separating sheets.
For the toroidal term use the stored individual shell actions, not
an independent field mesh. Restrict those tests back to the retained
space and return their work defect through the same magnetic solve:

.. math::

   H\,\delta x = -\left[C^T(P_{\rm rate}+T_{\rm rate}+f)
                           -(Hx+U)\right],\qquad \delta V=R\,\delta x .

Here :math:`C` maps the 172 amplitudes to the individual currents,
:math:`f` is the applied work on those currents, and :math:`R` contains
the two independent circuit rings. On the fixed drive the poloidal,
toroidal and applied terms change the joint voltage by 0.02029,
0.00074 and 0 mV RMS respectively. Their **signed sum** gives
**0.02022 mV RMS**, compared with **48.15 mV RMS** measured.
Over every combination of the three drives the ratio is at most
0.073%. This rules out this measured retained-work defect as the
main cause, not an error shared by both field reconstructions.
:download:`Individual equations <../validation/igrf_interface_transmission_2026-10-24/closed-work-at-169-20261203-172-free-physical-current-equations.npz>`;
:download:`primary response <../validation/igrf_interface_transmission_2026-10-24/closed-work-at-169-20261203-172-free-primary-retained-replay.npz>`;
:download:`offset response <../validation/igrf_interface_transmission_2026-10-24/closed-work-at-169-20261203-172-free-offset-retained-replay.npz>`.

The 3,541 smooth test rows agree with the earlier direct smooth
calculation to a relative norm of :math:`2.23\times10^{-13}`.
Across 512 equally spaced apex longitudes the **projected** 250 km
voltage falls from 59.52 to 41.97 mV RMS (169 to 172 patterns).
Its magnitude falls at 399 sites, but the maximum only falls from
167.98 to 147.98 mV. The RMS ratio ranges from 0.494 to 0.760
over the drive span. These are projections of physical test currents
onto the smooth space, not 512 independent perimeter measurements.
:download:`Signed work by site, order, rate and drive <../validation/igrf_interface_transmission_2026-10-24/closed-work-at-169-20261203-172-free-smooth-FAC-work-512.npz>`.

What is lost in the smooth footprint?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Keep the **172-pattern field** fixed. On each held-out circuit,
start with the projected test current. Restore its compact apex
profile while retaining the same 80 longitude orders. Then integrate
directly over its two compact longitude lobes. Finally compare that
integral with the independently assembled perimeter rows.

.. csv-table:: Fixed drive on both 250 km rings
   :header: "Change in the observation", "Signed site difference (mV RMS)"

   Restore the compact apex profile through order 80,2.588
   Restore longitude detail beyond order 80,7.618
   Direct current integral to perimeter,0.010
   Signed sum of all three changes,6.996

The rows add at each site **before** taking the RMS. The first two
changes in the toroidal component are 2.073 and 2.360 mV RMS;
the toroidal current integral and perimeter agree to 0.000028 mV.
The poloidal
longitude tail relative to the compact integral falls from 5.311 mV
at order 80 to 0.203 mV at 96 and 0.00012 mV at 128. Increasing the
support quadrature from 8 to 16 changes the direct integral by
0.199 mV RMS but its **difference** from order 80 by only 0.00040 mV
RMS. The small discrepancy at 128 is a fixed-quadrature comparison,
not an accuracy claim at that scale. The 384- and 768-longitude
rules agree to within :math:`2\times10^{-11}` mV RMS at these cutoffs.

These are Fourier orders in **traced apex longitude**, not geographic
spherical harmonic degrees. Integrate against the known harmonics of
each footprint, not a Fourier transform of the sixteen measurements.
The poloidal and toroidal contributions have RMS values of 5.274 and
5.260 V. Their signed sum is **48.15 mV RMS**. Through orders 8, 16,
32, 80 and 96 the compact test gives respectively 2.96, 31.70, 42.50,
44.25 and 47.95 mV RMS. Orders 9–32 alone account for 84.4% of the
projection along the measured voltage vector (dot product divided by
its squared norm). The bands need not be orthogonal on these sites.
Thus the discrepancy between smooth and compact tests matters, but
the failed zero-voltage check is already visible at much lower orders.
This is a measurement on fixed fields, not a lower-order re-solve.
:download:`Signed two-component changes and toroidal spectrum <../validation/igrf_interface_transmission_2026-10-24/closed-work-at-169-20261203-172-free-physical-observation-budget.npz>`;
:download:`executed calculation and input hashes <../validation/igrf_interface_transmission_2026-10-24/closed-work-at-169-20261203-172-free-physical-observation-budget.json>`.

:download:`Both components and the poloidal order and quadrature sweeps <../validation/igrf_interface_transmission_2026-10-24/closed-work-at-169-20261203-172-free-footprint-apex-longitude.npz>`;
:download:`input hashes and executed calculation <../validation/igrf_interface_transmission_2026-10-24/closed-work-at-169-20261203-172-free-footprint-apex-longitude.json>`.

.. _igrf-local-cell-work:

Does the missing work act on these footprints?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

On the same 172-pattern switch rate, test all 383 balanced pairs
formed from 12 apex cells and 32 longitudes. Subtract the part of each
test already represented by the 3,541 smooth FACs. In the physical
source measure :math:`du\,dv`, the remaining work defines a density:
its integral against any represented current gives that current's
work. This is not a magnetic-energy norm. No footprint voltage or
old approximate magnetic inverse enters the density calculation.

On the fixed drive the additional cells carry **42.8%** of the
combined squared work norm, yet add only **0.057 mV RMS** to the
voltage inferred at the 16 held-out sites. The signed disagreement
with the independent perimeter is 6.996 mV RMS with smooth tests
alone and 6.997 mV with both families. The circuit comparison uses
identical physical supports. The result does **not** show that letting
these currents move in the magnetic solve has no effect.

The two families test different places. Of the cell remainder's
squared norm, 42.1% lies in the innermost apex cell and 43.7% in the
outermost. Only 4.91% lies anywhere in the apex-radius range covered
by the 512 footprints (1.276–1.424 Earth radii), versus 34.1% for
the smooth work. These are integrals over resolved cells, not
point values at a singularity. The cell remainder is orthogonal
to the smooth work **globally**; their mutual term is retained in
each spatial bin. Neither part by itself is the physical induction
error of the trajectory.

:download:`Signed footprint contributions and work Grams <../validation/igrf_interface_transmission_2026-10-24/closed-work-at-169-20261203-172-free-closed-cell-work-512.npz>`;
:download:`source-work distribution, including mutual terms <../validation/igrf_interface_transmission_2026-10-24/closed-work-at-169-20261203-172-free-closed-current-locations.npz>`.

**Repeat on the re-solved field, keeping the measurements fixed.**
The 16 physical voltages move by 34.245 mV RMS from 172 to 184
patterns. The smooth-current work predicts that *signed change* to
**0.304 mV RMS**; even the worst linear combination of the three drives
has a relative discrepancy of 2.05% or less. This is much better than
the prediction of the absolute voltages. The signed difference between
physical and smooth observations has RMS 6.996 and 7.130 mV on the
two rates, with a normalized dot product of 0.99925. Thus the change
in measured voltage is predominantly a change in unbalanced smooth
current work, not a change in the footprint projection error. This
does not imply that the latter is fixed under future refinements.

At 184 patterns the cell remainder accounts for 56.8% of the combined
squared work norm. Of that remainder, 83.4% lies in the two end cells
and 6.58% in the apex range of the footprints. It changes the central
16 inferred voltages by 0.081 mV RMS. On the wider, **projected**
512-site survey the fixed-drive RMS falls from 41.97 to 30.30 mV;
313 sites improve, not all 512. Of the remaining smooth squared work,
65.1% is at longitude orders 17–32, well within the tested order 80.

Independently, repeat the :ref:`retained-equation replay
<igrf-172-current-replay>` on the 184-pattern rate. The measured
poloidal and toroidal work defects change its physical two-ring
voltage by 0.02142 and 0.00126 mV RMS separately, and 0.02127 mV
for their signed sum. The joint change is at most 0.093% of the
observed voltage over the three-drive span. The physical residual
is still 25.62 mV RMS on the fixed drive. This excludes the measured
retained-work defect, not a shared field error or missing currents.
:download:`Individual equations <../validation/igrf_interface_transmission_2026-10-24/closed-bands-at-172-20261203-184-free-physical-current-equations.npz>`;
:download:`primary <../validation/igrf_interface_transmission_2026-10-24/closed-bands-at-172-20261203-184-free-primary-retained-replay.npz>` and
:download:`offset replay <../validation/igrf_interface_transmission_2026-10-24/closed-bands-at-172-20261203-184-free-offset-retained-replay.npz>`;
:download:`signed smooth work on 512 sites <../validation/igrf_interface_transmission_2026-10-24/closed-bands-at-172-20261203-184-free-smooth-FAC-work-512.npz>`;
:download:`cell contributions <../validation/igrf_interface_transmission_2026-10-24/closed-bands-at-172-20261203-184-free-closed-cell-work-512.npz>`;
:download:`spatial work Grams <../validation/igrf_interface_transmission_2026-10-24/closed-bands-at-172-20261203-184-free-closed-current-locations.npz>`.

.. _igrf-crossed-current-field:

Does changing field degree undo the current improvement?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Rebuild the poloidal work from the physical spectra of all currents,
including both original and added FACs. Keep every self and mutual
term through degree :math:`L`. For each of four nested current spaces
solve :math:`(T+\sum_{\ell=1}^L P_\ell)x_L=-U` at seven degrees.
The toroidal field, applied work, radial nodes and source quadrature
stay fixed. These are **28 re-solves**, not a low-pass filter applied
to one solution. The current shapes stay fixed as the field changes.

Measure the same 16 held-out voltages in two ways. First use the
degree-96 perimeter rows on every solution. Then use the curved FAC
test integral through the solve degree, with support quadrature 24.
Both use the same toroidal observer. At degree 96 the two poloidal
measurements agree within 0.011 mV RMS on every fixed-drive case.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/closed-bands-at-172-20261203-P-cross-172-same-circuits.png
   :alt: As the poloidal solve degree increases, the signed changes become small compared with the 48 mV residual at 172 current patterns.

   Left: the physical target is zero. Right: take differences **at
   each site** before forming the RMS. Successive degree increments
   are not all the same size.

Going from 169 to 172 patterns improves the joint fixed-drive RMS
at every tested degree with either observer. With the degree-96
observer the RMS ratio is 0.470–0.783 over all drive combinations
and all seven degrees. From 92 to 96 the change at 172 patterns
is 0.393 mV RMS with that observer, or 0.756 mV with the matched
observer. The matched residual is still **48.14 mV RMS** at 96.
The effect of changing current space itself depends on field degree:
the signed 169-to-172 change shifts by 5.37 mV RMS from degree 72
to 80, but only 0.179 mV from 92 to 96 (fixed observer).

At 172 patterns, replacing the original poloidal matrix by the
reconstructed degree-96 matrix changes the signed voltage by 0.02031
mV RMS. The earlier single-rate poloidal defect predicted 0.02029;
their signed difference is 0.00062 mV RMS. This is a check on the
assembly, not a bound on degrees above 96 or on the toroidal field.
:download:`Signed voltages for all cases and drives <../validation/igrf_interface_transmission_2026-10-24/closed-bands-at-172-20261203-P-cross-172-same-circuits.npz>`;
:download:`calculation and input hashes <../validation/igrf_interface_transmission_2026-10-24/closed-bands-at-172-20261203-P-cross-172-same-circuits.json>`;
:download:`plot script <../validation/igrf_interface_transmission_2026-10-24/plot_poloidal_switch_convergence.py>`.

.. _igrf-band-release:

What does separating longitude scales change?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Generate three responses from the smooth current work, one per
drive, without using the observed voltages. Split **each response**
into orders 0–8, 9–16, 17–32 and 33–80. Every piece is still a
balanced closed FAC with zero upper work. Summing the four pieces
recovers the unsplit current exactly. One shared amplitude per drive
therefore gives the original response, while releasing the bands
in succession enlarges the same physical trial space. No order is
discarded. All 172 earlier amplitudes can readjust in each case.

For each grouping take the corresponding sums of the columns of
:math:`D=R_{\rm new}-R_{\rm old}H^{-1}B` (new-to-retained mutual
work :math:`B` has 172 rows). Project the parent voltage off those
columns, using the **same** amplitudes on both rings. For 175, 178,
181 and 184 currents the remaining fixed-drive RMS is respectively
**32.71, 25.57, 14.77 and 8.62 mV**. These are lower bounds before
the magnetic solve, not the achieved voltages. They do not assume
that the physical amplitudes minimize the circuit error. The bounds
apply to the stated current and field representations only.
:download:`Parent voltages and twelve independent response columns <../validation/igrf_interface_transmission_2026-10-24/closed-bands-at-172-20261203-twelve-response-limit-both-rings.npz>`.

**After the magnetic re-solves.** No voltage is fitted. Use the
fixed physical drive and the two independent eight-site rings,
excluding the represented control on each. A band count of one
keeps the entire response tied. Each further release unties the
lowest remaining band from the bands above it.

.. csv-table:: Held-out 250 km voltage (mV RMS)
   :header: "Patterns", "Primary", "Offset", "Joint", "Joint lower bound", "Signed change from preceding solve"

   172,60.89,30.48,48.15,48.15,—
   175,45.80,29.00,38.33,32.71,22.54
   178,46.33,34.20,40.72,25.57,12.54
   181,28.87,23.44,26.30,14.77,19.16
   184,25.05,26.19,25.62,8.62,11.38

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/closed-bands-at-172-20261203-184-free-scale-comparison.png
   :alt: The residual decreases overall but not monotonically; eleven of sixteen circuits improve and five worsen.

   The dashed line allows arbitrary new amplitudes subject to the
   earlier equations. The solid line also satisfies the new magnetic
   equations. At right each segment connects the two solutions at
   one site. The physical target is zero, not the dashed line.

At 184 currents the part orthogonal to all twelve responses is
8.62 mV RMS. The part inside their span is still 24.13 mV RMS.
These add in quadrature. That second part cannot simply be removed
by choosing amplitudes: this would abandon the new current
equations. The predicted response columns times the **solved**
amplitudes reproduce the measured change to 0.00041 mV RMS.
The largest residual falls from 121.61 to 49.08 mV at 270°.
The joint RMS ratio ranges from 0.332 to 1.003 over combinations
of the three drives. There is no uniform improvement.

Rebuilding the poloidal work at the same seven degrees as above and
re-solving all five spaces gives **35 further solves**. On the fixed
drive, 184 improves on 172 at each degree with either observer.
From degree 92 to 96 the signed change at 184 is 0.391 mV RMS with
the fixed observer and 0.754 mV with the matched one. The matched
residual at 96 is 25.61 mV. These small changes do not account for
the much larger differences between current spaces.

Other observations on **the same free rates**:

* With geographic fields P208/T384 the 100 km circuit changes from
  −158.86 to −89.47 mV. With P208/T208 the 500 km circuit changes
  from −71.81 to −58.23 mV, but the separate 250 km represented
  control gets worse, +42.65 to +50.45 mV. These observers have
  different cutoffs from the two rings; do not pool the residuals.
* On the 44 closed contours at edge quadrature 8, the largest
  circulation defect relative to peak enclosed current is 7.66%,
  1.67%, 0.246% and 0.255% with 96, 160, 192 and 224 meridional
  field intervals. Only the observing mesh changes here.
* The summed poloidal source and volume work matrices agree to
  relative 1.1 × 10⁻¹⁵. On the fixed drive the reconstructed work
  differs from the solve by 6.89 × 10⁻⁸ relative. Change-field
  self work and signed mutual work with the parent differ by
  5.38 × 10⁻⁷ and 7.41 × 10⁻⁶ relative. This is magnetic work
  at a switch, not trajectory energy conservation.

:download:`Nested solutions and site voltages <../validation/igrf_interface_transmission_2026-10-24/closed-bands-at-172-20261203-184-free-scale-comparison.npz>`;
:download:`independent response replay <../validation/igrf_interface_transmission_2026-10-24/closed-bands-at-172-20261203-184-free-two-ring-physical-check.npz>`;
:download:`35 degree and current combinations <../validation/igrf_interface_transmission_2026-10-24/closed-bands-at-172-20261203-P-cross-184-same-circuits.npz>`;
:download:`geographic circuits <../validation/igrf_interface_transmission_2026-10-24/closed-bands-at-172-20261203-184-free-Faraday.npz>`;
:download:`circulation and current <../validation/igrf_interface_transmission_2026-10-24/closed-bands-at-172-20261203-184-free-matched-Ampere.npz>`;
:download:`poloidal work <../validation/igrf_interface_transmission_2026-10-24/closed-bands-at-172-20261203-184-free-physical-poloidal-energy.npz>`;
:download:`figure source <../validation/igrf_interface_transmission_2026-10-24/closed-bands-at-172-20261203-184-free-scale-comparison.py>`.

How much of the magnetic-rate error do the circuits see?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Test the **same eight primary 250 km circuits** on four independently
re-solved rates. Their imposed voltage is zero. Measure the poloidal
part both on the compact curved currents and on their perimeters.
The toroidal part uses the same weak load: the two totals are not
independent measurements of that component.

.. csv-table:: Fixed drive; eight sites, with the represented control excluded
   :header: "Free current patterns", "Perimeter RMS (mV)", "Current vs perimeter RMS difference (mV)", "Minimum missing squared magnetic norm / solved squared norm"

   169,79.48,0.0127,9.77e-10
   172,60.89,0.0128,6.56e-10
   184,25.05,0.0128,1.20e-10
   193,12.36,0.0132,2.58e-11

The last column is a **lower bound**, not an estimate of the total
error. Remove the solved current space from the eight test fields in
the magnetic inner product. The positive remaining Gram gives the
least squared field norm compatible with their eight measured work
defects and the retained equations. The source- and volume-integrated
test Grams agree to within :math:`5\times10^{-14}` in relative
quadratic form. The poloidal test self-work and curved-leg work use
the same quadrature and Green grid.

For comparison, the *actual* 172-to-184 rate change has squared
magnetic norm :math:`4.84\times10^{-7}` of the new rate's squared
norm (0.070% in field norm), computed from the difference field
with all mutual terms.
That small change moves the signed voltages on the two rings by
34.25 mV RMS. Thus global magnetic energy and finite-circuit Faraday
answer different questions even on exactly the same solutions.
Neither the lower bound nor the switch rates test the energy balance
of a time history.

:download:`172-pattern signed voltages and magnetic work <../validation/igrf_interface_transmission_2026-10-24/closed-work-at-169-20261203-172-free-curved-ribbon-energy.npz>`;
:download:`184-pattern signed voltages and magnetic work <../validation/igrf_interface_transmission_2026-10-24/closed-bands-at-172-20261203-184-free-curved-ribbon-energy.npz>`;
:download:`calculation and input hashes <../validation/igrf_interface_transmission_2026-10-24/closed-bands-at-172-20261203-184-free-curved-ribbon-energy.json>`.

How much could a restricted field check miss?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Suppose we refine the toroidal field but cannot afford to rebuild
every column. Let :math:`H=P+T` be the refined magnetic work, with
fixed positive definite poloidal work :math:`P` and nonnegative
toroidal work :math:`T`. We know :math:`B=HS` on selected fields
:math:`S`, tested against **every** current. Measuring only
:math:`S^T H S` would not suffice. Solve the restricted equations
for :math:`Sy` and compute :math:`r=By+U`, using the same upper
work :math:`U` as in the full problem.

The missing correction :math:`z` obeys :math:`Hz=-r`. Since
:math:`S^T r=0`, symmetry gives :math:`B^T z=0`. Positivity gives
:math:`z^T P z\le -z^T r` on each drive. In a basis :math:`N` of
that null space with :math:`N^T P N=I`, write :math:`z=Nw`.
Completing the square gives

.. math::

   \left\|w+\tfrac12 N^T r\right\|\le\tfrac12\|N^T r\|.

Thus on a unit vector of site weights :math:`q`, the missing
voltage :math:`q^T Rz` lies within
:math:`\|q^T RN\|\|N^T r\|/2` of :math:`-q^T RNN^T r/2`.
Use a fixed observation matrix :math:`R`. This is conditional on
accurate measured actions and symmetric magnetic work. It does not
bound a change to the observer, source space or boundary law.

Check against the known 172-pattern solution. Hide the last one,
two or three columns of the toroidal work, keeping all test rows.
For each case take :math:`q` along the centre of the resulting
voltage enclosure. Divide by four for comparison with sixteen-site
RMS. With one hidden column the interval is 46.86–49.29 mV and
the actual projection is 48.15 mV. With three it is 18.81–78.40 mV
and the actual projection is 47.85 mV. **These are directional
intervals**, not two-sided bounds on RMS. A positive lower endpoint
does give a lower bound on the RMS.
:download:`Hidden-column controls <../validation/igrf_interface_transmission_2026-10-24/closed-work-at-169-20261203-172-free-hidden-current-check.npz>`;
:download:`calculation and input hashes <../validation/igrf_interface_transmission_2026-10-24/closed-work-at-169-20261203-172-free-hidden-current-check.json>`.

Apply the control to the 184-pattern space itself. On **all 191
shells**, increase the meridional field intervals from 96 to 128.
The 15 measured directions span all five native comparison solutions,
not all possible 184-pattern solutions at the finer field resolution.
For the fixed drive, re-solving in these directions changes the 16
signed site voltages by **0.144 mV RMS**. The residual returned through
the native inverse predicts a further **0.325 mV RMS**; it is not a
fine-field re-solve. Refined source and volume work agree to
:math:`1.5\times10^{-13}` on these fields, scaling each entry by the
geometric mean of the self-works. Testing their fields against the
individual currents recovers the same work to :math:`4\times10^{-11}`.

The positive-work enclosure for the full refined solve still includes
zero and voltages larger than the 25.62 mV native residual. Thus the
small restricted change is **not yet a bound** on the effect of the
field mesh. To tighten it, use the residual on all 184 current
equations to generate one additional magnetic field per drive; no
observed voltage or new current unknown enters that choice.
:download:`All refined actions, work checks and conditional enclosures <../validation/igrf_interface_transmission_2026-10-24/closed-bands-at-172-20261203-condensed-T128-check.npz>`.

Two comparisons now answer different questions. **At fixed current
space**, select a response with the native inverse applied to the
refined residual; remove components along already measured fields
using their *refined* mutual work. Measure these three new fields,
solve in both spaces, and use the remaining all-row residual for
the enclosure. A bound on the signed mesh-induced change **below**
the native residual would exclude this mesh change as a complete
explanation, even without a full refined matrix. It would not bound
the continuum error.

**At fixed field mesh**, instead use the residual of the 184-pattern
solution on the original individual current equations. Generate a
smooth response per drive, then let both smooth and compact cells
relax, then let all original currents relax. Take the differences
between successive responses. The old inverse selects these shapes
only. Their new fields, mutual work and electromagnetic forcing
determine their amplitudes. Tying the three parts reproduces the
unsplit trial; allowing their amplitudes to vary is a nine-direction
extension. Neither comparison selects a current by its voltage on
one of the held-out circuits.

.. _igrf-shell-observation-witness:

Can the finer field eliminate the discrepancy for every drive?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Not on the same 184 current patterns with the sixteen ring
observations held fixed.** A single admissible counterexample is
enough here. This is a finite-mesh statement, not a proof that the
continuum equations fail.

The measured toroidal fields give more information than positivity
alone. In one radial block let :math:`J_{ij}` be the work of trial
current :math:`i` on measured field :math:`j`, and let :math:`G`
be the volume-energy Gram of those fields. Then
:math:`J G^{-1} J^T` is their projected energy, a lower bound on the
block's toroidal work for *every* trial current. Sum over 24 disjoint
blocks covering all 191 shells and add the known poloidal work.
This is an energy estimate; no current can vary independently on
the blocks. The worst block discrepancy between current and volume
work is :math:`1.8\times10^{-9}` in the self-work-scaled matrix norm;
the smallest normalized volume-Gram eigenvalue is 0.0078.

Let :math:`Cd` be the centre of the resulting sixteen-site voltage
ellipsoid on drive :math:`d`. Write its squared radius along a unit
site vector :math:`q` as :math:`(q^T W q)(d^T D d)`. Zero can belong
to this ellipsoid only if
:math:`d^T C^T W^{-1} C d\le d^T D d`.
On the original fixed drive the ratio's square root is 0.481: zero
is still allowed. Over all combinations of the three physical drives
it ranges from 0.316 to **1.198**. For the most separated drive,
normalize to unit physical surface RMS and hold both drive and site
weights fixed. The signed projection divided by :math:`\sqrt{16}`
lies in **[2.63, 29.30] mV**; even using only the positive poloidal
energy floor gives **[0.77, 31.08] mV** for that same projection.
Thus the sixteen voltages cannot *all* be zero on this drive when the
toroidal work is refined from 96 to 128 meridional intervals. This
does not say that each site fails, or that changing the observer
cannot matter. The drive and weights diagnose the already measured
fields; they were not used to choose FACs or fit the magnetic solve.

**Where does that signed signal come from?** Keep the drive and
weights fixed, including the division by four. The native physical
signal is 15.94, 16.35, 17.47, 18.08 and 15.75 mV on the 172, 175,
178, 181 and 184 current spaces. Unlike the original fixed-drive
RMS, this component barely changes from the first to the last space.
At 184, independently measured work on smooth closed FAC tests
accounts for 13.60 mV. The compact-cell remainder contributes
−0.0013 mV; 2.15 mV is not recovered by those projections. Orders
9–16 and 17–24 in traced apex longitude contribute +4.07 and
+10.12 mV, respectively; orders above 32 contribute −0.80 mV.
These are signed contributions, not fractions of energy. They put
most of this particular discrepancy inside the already tested smooth
current scales. The :ref:`independent current ledgers
<igrf-local-cell-work>` precede selection of the drive and weights.

This is not a site combination to which the twelve added currents
are blind. Its unit site-weight vector has projection norm 0.984
onto their measured voltage responses. Of the +15.75 mV signal,
−0.63 mV lies in the site pattern those currents cannot change and
+16.37 mV in the part they can change. The *magnetic equations*,
not a least-squares fit to those sites, fix the actual amplitudes.
The independent response rows reproduce this signed result to
0.00007 mV. The ability to fit a voltage is not convergence.

**What if the observation changes with the field mesh too?** Three
other physical circuits were observed during both field assemblies.
Cross the mesh used to solve the rates with the mesh used to observe
those same rates. On the original fixed drive, in the 15 measured
field directions spanning the native comparison solutions:

.. csv-table::
   :header: "Held-out circuit", "Both native (mV)", "Only observer refined", "Only rate refined", "Both refined"

   3 · 100 km,−89.916,−89.932,−90.069,−90.084
   7 · 500 km,−56.132,−56.133,−56.292,−56.293

Circuit 0 is a represented control and is not counted as a pass.
These two held-out comparisons test observation and work together;
unlike the sixteen-site bound, they do not enclose rates outside
the measured field directions.
:download:`Crossed observations and radial work estimates <../validation/igrf_interface_transmission_2026-10-24/closed-bands-at-172-20261203-condensed-15-matched-shell-observations.npz>`;
:download:`fixed drive/site witness and signed intervals <../validation/igrf_interface_transmission_2026-10-24/closed-bands-at-172-20261203-condensed-15-matched-shell-observations-drive-witness.npz>`;
:download:`input hashes and executed check <../validation/igrf_interface_transmission_2026-10-24/closed-bands-at-172-20261203-condensed-15-matched-shell-observations-drive-witness.json>`.

**Three additional fields settle the original-drive mesh question.**
Apply the native inverse to the three residuals of the restricted
fine-mesh equations. Measure these fields on all 191 shells and test
them on every original and added current. The native and 18-field
restricted fine solves give 25.622 and 25.648 mV RMS; their signed
site difference is 0.327 mV RMS. The measured new source- and
volume-work Grams agree to :math:`4.0\times10^{-14}` in units of the
two self-works; the old/new mutual work agrees in both directions to
:math:`5.1\times10^{-11}` in the same units.

The small change in these 18 fields is not itself the conclusion.
With only :math:`H\succeq P`, the full fine-mesh solution on **all
184 current amplitudes** must give 25.04–26.25 mV RMS on the fixed
drive (endpoints rounded outwards). With the same 24 radial blocks
as before, this tightens to **25.25–26.19 mV**. The signed change
from the native solution is at most **0.87 mV RMS**. With this last
estimate each of the sixteen individual site intervals excludes
zero; the smallest absolute lower endpoint is 0.99 mV. The frozen
diagnostic drive/site projection, previously enclosed only between
2.63 and 29.31 mV, now lies between **15.71 and 15.84 mV**.

This result is not limited to the two plotted drives. Write
:math:`V_0` for the independently observed native voltages and
:math:`F=V_0^T V_0`. For **every** drive the norm of the signed
change, divided by the native voltage norm, is bounded by

.. math::

   \sqrt{\lambda_{\max}((C-V_0)^T(C-V_0),F)}
   +\sqrt{\lambda_{\max}(W)\,\lambda_{\max}(D,F)}.

Here the first term is the centre shift and the second encloses the
unmeasured fields. They are 0.03225 and 0.03005. Even their sum
is below 6.3%. This rules out this particular work-mesh refinement
as an explanation **uniformly over the three-drive span**. No claim
is made about a new current space, change in the observing mesh,
or continuum limit. Where both the work and the observation were
refined on the 18 measured fields, circuits 3 and 7 give −89.85 and
−56.22 mV, compared with −89.92 and −56.13 mV natively.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/closed-bands-at-172-20261203-condensed-18-matched-shell-observations-drive-witness.png
   :alt: With eighteen measured fields both drives exclude zero; the signed interval for the frozen drive narrows around 15.8 millivolts.

   P and P + T blocks are **lower bounds used in the error analysis**.
   Every magnetic solve includes both poloidal and toroidal work.
   The drive and site weights on the right are unchanged from the
   first measurement.

:download:`Restricted solves and reciprocal field tests <../validation/igrf_interface_transmission_2026-10-24/closed-bands-at-172-20261203-residual-T128-check.npz>`;
:download:`matched observations and full-space bounds <../validation/igrf_interface_transmission_2026-10-24/closed-bands-at-172-20261203-condensed-18-matched-shell-observations.npz>`;
:download:`frozen signed intervals and provenance <../validation/igrf_interface_transmission_2026-10-24/closed-bands-at-172-20261203-condensed-18-matched-shell-observations-drive-witness.npz>`;
:download:`figure source <../validation/igrf_interface_transmission_2026-10-24/closed-bands-at-172-20261203-condensed-18-matched-shell-observations-drive-witness.py>`.

.. _igrf-current-family-release:

Does the residual respond to missing current equations?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Starting from the 184-pattern rate, generate nine responses to
unbalanced current equations. Rising from smooth FACs to smooth
plus compact cells to all original currents gives three *nested*
responses per drive. Separate their successive differences; then
measure their actual magnetic fields, including every mutual term,
before solving for the amplitudes. The final difference is not a
pure cap or sheet current: it includes readjustment of earlier
currents and can receive upper-boundary work. No held-out circuit
enters the selection or solve.

.. csv-table:: Same field mesh, boundary law and sixteen circuits
   :header: "Currents released beyond 184", "Fixed-drive RMS (mV)", "Frozen drive/site projection (mV)"

   None,25.62,15.75
   Smooth responses only,28.63,9.56
   Compact-cell increments only,32.03,15.47
   Remaining full-current increments only,18.89,8.95
   Smooth plus compact-cell increments,29.93,10.59
   All three families tied within each drive,20.79,4.21
   All nine responses free (193 patterns),16.91,5.49

The ratios of new to old sixteen-site RMS range from **0.259 to
0.864** over every nonzero combination of the three drives. The
original fixed drive changes by **25.26 mV RMS site by site**;
ten sites improve, six worsen. Independently measured response
columns and physical amplitudes reproduce that change to 0.00015 mV
RMS. Even freely chosen amplitudes of these nine responses cannot
cancel the 4.07 mV RMS outside their site-response span. Such a fit
is not used. The frozen diagnostic projection falls from 15.75 to
5.49 mV, whereas the finer-work estimate with all 184 currents
readjusting put it between 15.71 and 15.84 mV. This distinguishes
a change in *current representation* from this change in *field
mesh*. It does not transfer the 184-pattern error bounds to 193.

How large is the failure in physical terms? At the switch the
closed circuits do **not** require either magnetic contribution
to vanish separately. On these same sixteen footprints their RMS
values at 193 are 5.260 V (poloidal) and 5.267 V (toroidal), while
their signed sum is 0.01691 V. Normalize by the pooled component
RMS, :math:`\sqrt{(\|P\|^2+\|T\|^2)/2}`, using the same site norm
in the numerator. This gives 0.32% on the fixed drive and
0.25–0.46% over all three-drive mixtures, versus 0.49% and
0.45–0.99% at 184. This is a cancellation scale, not a chosen
acceptance tolerance or a relative error to an exact zero.

**Which equations are still unbalanced?** Sum the physical field
first, then measure its work separately on all 5,845 original
currents and 15 added FACs. Return the defects on the 193 retained
equations through the solved magnetic matrix. On the fixed drive
this changes the sixteen voltages by only **0.0189 mV RMS**; even
the worst drive mixture changes its site-vector norm by at most
0.165% in this replay. This is not a bound on omitted currents.

The unbalanced smooth-FAC equations predict the **signed change**
from 184 to 193 to within **2.75 mV RMS** out of 25.26 mV. Adding
the fifteen FACs to the *test-current projection* reduces that
disagreement to **1.76 mV**. Neither projection predicts the
absolute voltages this closely: on the new rate the smooth-test
error is **9.37 mV RMS** (5.73 mV poloidal, 4.56 mV toroidal),
and the extended-test error is **9.44 mV**. These signed terms
need not add in RMS. Projecting a test current changes the
measurement, not the solved field. The physical perimeter remains
the acceptance test. Of the remaining squared work on smooth
current densities, 84.1% lies at longitude orders 9–32 on the
fixed drive, well inside the tested order 80. This is why another
response to the current equations is more informative than just
increasing the longitude cutoff.

:download:`Individual current equations <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-physical-current-equations.npz>`;
:download:`smooth-current work around the ring <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-smooth-FAC-work-512.npz>`;
retained-equation response on the
:download:`primary <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-primary-retained-replay.npz>` and
:download:`staggered <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-offset-retained-replay.npz>` rings;
projected and physical components on the
:download:`primary <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-primary-measured-projection.npz>` and
:download:`staggered <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-staggered-measured-projection.npz>` rings.

**Cross current space and poloidal field resolution.** Repeat the
solve independently at degrees 64, 72, 80, 84, 88, 92 and 96.
At each degree free the 184 parent currents, then 187 (smooth
responses added), 190 (also compact currents), or all 193.
Rebuild all poloidal mutual terms from the original and new physical
spectra; retain the same toroidal work and boundary forcing.
Observe each solution at the same sixteen sites with (i) the fixed
degree-96 perimeter and (ii) curved FAC tests at the solve degree.
Both share the toroidal observation. At **every** degree, 193
improves on 184 for every nonzero combination of the three drives
with either measure (largest RMS ratio under 0.865).

At 193, the matched RMS at degrees 88, 92 and 96 is 16.936,
16.951 and 16.907 mV. The last scalar change is only 0.044 mV;
the RMS of the **signed site changes** is 0.943 mV, or 0.449 mV
with the observer held fixed. The last matched increment can
reach 12.4% of the finer site norm for another drive. Neither the
near-constant RMS nor a small matrix residual establishes
convergence above degree 96. Replacing the assembled degree-96
poloidal work by the independent source reconstruction changes
the 193-pattern voltages by 0.0192 mV RMS on the fixed drive.
At that same degree the curved FAC and perimeter poloidal readings
on the re-solved currents differ by 0.0109 mV RMS.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-P-cross-same-circuits.png
   :alt: The 193-current solution improves the residual at every tested degree. Signed site differences persist even when the overall RMS barely moves.

   Fixed upper drive, sixteen held-out 250 km circuits. Each point
   is a new solve; different degree increments are labeled explicitly.
   :download:`Signed measurements and matrix replays for all 28 solves <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-P-cross-same-circuits.npz>`.

Same-rate checks at 193:

* Change only the toroidal **observer** from 96 to 128 meridional
  intervals on all 191 shells, with identical physical footprints.
  On the actual 184 and 193 rates the signed site changes are
  respectively 0.000212 and 0.000227 mV RMS. Compute these small
  differences on the physical FACs and sheets, not by unpacking
  rounded trial-coordinate voltages. Even the worst combination
  of the three drives at 193 moves by less than 0.006% of its
  native site-vector norm. At this finer observer the signed
  source change is still **25.262 mV RMS**; the RMS ratio over
  all drives remains 0.259–0.864. This is not independent of the
  shell Poisson formulation and does not bound the geographic
  harmonic cutoff error.
* Refine **both** work and observation at 184. On the same fixed
  drive, the complete finer-work voltage is enclosed between
  25.256 and 26.184 mV RMS; each individual site excludes zero
  (smallest guaranteed magnitude 0.995 mV, to three decimals).
  The same frozen signed diagnostic lies between 15.716 and
  15.836 mV. On the new currents but the old work, it is
  5.491 mV on that observer. Only the first two intervals
  enclose a full finer-work solve.
* The primary and offset ring RMS are 12.36 and 20.47 mV. On the
  primary ring the compact-current and perimeter observations differ
  by 0.0132 mV RMS; the toroidal observation is shared. The
  geographic P208/T384 100 km circuit changes from −89.47 to
  −21.66 mV; the P208/T208 500 km circuit changes from −58.23 to
  +2.90 mV. The 100 km value at P208/T208 is still −54.62 mV:
  changing the geographic toroidal observation cutoff changes its
  absolute reading by 32.96 mV. Its improvement on re-solving is
  visible at both cutoffs; its absolute value is not certified.
* On 44 closed Ampère contours at edge quadrature 8, the largest
  defect relative to peak enclosed current is 7.53%, 1.74%, 0.345%
  and 0.277% at 96, 160, 192 and 224 meridional field intervals.
* Independent total poloidal source and volume work agree to
  :math:`8.1\times10^{-16}` relative. On the fixed drive, the
  independently reconstructed new and increment self-works differ
  from the solve by :math:`8.5\times10^{-8}` and
  :math:`8.2\times10^{-9}` relative. The signed mutual work of
  parent and increment differs by 0.0161% of that mutual term,
  or :math:`9.8\times10^{-7}` of the geometric mean of the two
  self-works. These are magnetic **rate** checks at the switch.

Thus work on smooth closed FACs predicts much of the observed
voltage, but freeing only those responses need not improve the
whole field. Coupling to the other responding currents matters.
To test this new solution at the finer work resolution, keep the
18 measured fields, whose actions were saved on **all** physical
currents, and add the actual 193-minus-184 field for each of the
three drives. The latter is a difference of signed FAC and sheet
amplitudes, not a subtraction of two magnetic energies. These three
fields reconstruct the differences of the saved physical currents
to within :math:`8\times10^{-16}` relative. On the native work,
the change field is 0.259% of the new total magnetic rate norm on
the fixed drive. Its poloidal and toroidal mutual work with the
parent have opposite signs. A small change in total energy need
not mean a small change in the signed voltages.

**Measured finer work at 193.** Using all 191 shells, re-solve the
upper load on these 21 measured fields and apply both observers to
each rate. On the finer observer the fixed-drive RMS goes from
16.907 mV (native work) to **17.045 mV** (refined work). The signed
site change is 0.422 mV RMS. The value 17.045 is a *restricted*
solve: use the positive magnetic-work bound for the directions not
measured. Its conservative RMS interval on the full 193-pattern
space is **8.28–29.05 mV**, rounded outwards. This overlaps the
184-pattern fixed-drive interval. Reconstructing the native voltages
from these field coordinates agrees with the direct physical currents
to 0.00129 mV RMS on the fixed drive.

For a drive :math:`d`, the full voltage is inside the ellipsoid
with centre :math:`Cd`, site Gram :math:`W` and squared radius
:math:`d^TDd` in the :math:`W^{-1}` norm. Zero is outside for
every nonzero drive if the smallest generalized eigenvalue of
:math:`(C^TW^{-1}C,D)` exceeds one. Its square root is **1.619**
here (the others are 3.408 and 5.264). Thus the full finite-space
fine-work solution **cannot** give zero on all sixteen circuits
for any nonzero drive in this span. The signed site sum on the
*previously frozen* drive and weights is **3.096–7.888 mV**,
rounded outwards, compared with **15.716–15.836 mV** on the
184-pattern space. This particular improvement survives both
mesh changes and the unmeasured current directions. It is not
an extrapolation to a finer field or a trajectory energy test.
A manufactured coupled-current problem checks the recovered rates
against solving with the full finer matrix directly.

:download:`Matched 193-pattern field measurements, rates and full-space bounds <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-matched-shell-observations.npz>`.

**Do both field resolutions and the source space interact?** Keep
one fixed physical perimeter (degree-96 poloidal, 128-interval
toroidal) and reuse the measured toroidal actions. Independently
build the poloidal mutual work through each of the seven degrees,
then re-solve on 184 and 193 currents with the native and finer
toroidal work. No field is extrapolated. For each finer result,
bound the effect of currents outside the measured fields with the
same volume-energy lower bound but the *new* poloidal work.

.. csv-table:: Previously frozen signed diagnostic, full finer-work enclosure (mV, rounded outwards)
   :header: "Poloidal degree", "184 currents", "193 currents"

   92,11.23 to 20.14,0.81 to 9.93
   96,15.27 to 16.28,3.05 to 7.93

This diagnostic improves even with the two field resolutions crossed
at **both** degrees. The intervals here use independently rebuilt
poloidal work, not the original assembled degree-96 matrix. Do not
extend this conclusion to every degree. At degree 64 the 21 fields
chosen for the degree-96 rate already miss **6.12 mV RMS** of the
*known native* 193-pattern solution's signed readings. At degrees
92 and 96 this same test misses 0.503 and 0.019 mV. The apparently
flat restricted finer-mesh RMS (17.33 to 17.05 mV from 64 to 96)
would mask that loss. At degree 92 the fixed-drive fine solution
still excludes zero but the bound does not exclude zero for every
drive mixture. At degree 96 it does, including with independently
rebuilt poloidal work. This is a finite-space result.
:download:`Crossed rates, fixed physical observations and uncertainty matrices for all fourteen cases <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-crossed-P-T-work-21-fields.npz>`.

**Tightening the full-space check.** Three further magnetic fields
selected from the work-equation residual give 24 measured fields
at 193 patterns. With the assembled degree-96 poloidal work, the
full 193-pattern finer-work RMS is now enclosed in **16.90–17.00 mV**
on the fixed drive. This is not just the RMS of the 24-field
restricted solve (16.939 mV). With the separately rebuilt poloidal
work, the corresponding degree-96 enclosures are **24.65–26.96 mV**
for 184 currents and **15.91–18.37 mV** for 193. They no longer
overlap: on this fixed physical observation, the improvement
survives refining the work and allowing every current to readjust.
At degree 92 the two enclosures still overlap (13.70–41.46 and
5.20–32.62 mV). These are deterministic bounds within the measured
discretization, not confidence intervals for a continuum prediction.
:download:`Assembled poloidal work, 24 fields <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-24-matched-shell-observations.npz>`;
:download:`independently rebuilt work at all seven degrees <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-crossed-P-T-work-24-fields.npz>`.

:download:`All independent current-family re-solves <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-current-family-comparison.npz>`;
:download:`physical two-ring measurements and response replay <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-two-ring-physical-check.npz>`;
:download:`same physical currents on both shell meshes <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-physical-circuits-two-meshes.npz>`;
:download:`crossed work and observation with the 184-pattern bound <../validation/igrf_interface_transmission_2026-10-24/closed-bands-at-172-20261203-condensed-18-matched-shell-observations-matched-rings.npz>`;
:download:`curved-current work on the primary ring <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-curved-ribbon-energy.npz>`;
:download:`geographic Faraday <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-Faraday.npz>`;
:download:`Ampère contours <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-matched-Ampere.npz>`;
:download:`independent poloidal energy of parent and change <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-physical-poloidal-energy.npz>`.

.. _igrf-202-current-release:

Nine more current responses: which circuits improve?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Keep the applied upper drive, ionospheric law, geometry and magnetic
work resolution unchanged. Re-solve all 202 current amplitudes, then
measure their field without using the test voltages to choose them.
On the two original longitude rings the primary and offset RMS are
**9.04 and 9.30 mV**. Combined, 193 → 202 changes the signed readings
by 16.01 mV RMS, while the residual falls from **16.91 to 9.17 mV
RMS**; 11 of 16 sites improve. The ratio of new to old RMS lies
between 0.233 and 0.873 (rounded to three decimals) over every
nonzero combination of the three drives. On the fixed drive the
poloidal and toroidal terms have RMS 5.265 and 5.263 V, so their
residual is 0.174% of their pooled RMS, not zero.

Keep both solved rates fixed and refine just the toroidal field
used to read these same 16 circuits, from 96 to 128 meridional
intervals on every radial shell. This changes the signed readings
by less than 0.00023 mV RMS for each rate; the same eleven sites
improve. The independently stored 193 readings replay exactly on
both meshes. This checks the observation on these two rings, not
the effect of changing the work used to determine the rates.
:download:`Physical circuit readings on both field meshes <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-native-and-refined-perimeters.npz>`.

Apply the *solved* amplitudes to the nine response columns measured
before the solve. This reproduces the independently observed signed
voltages to 0.000062 mV RMS. The part of the observed change
orthogonal to those columns is 0.000043 mV RMS. This verifies the
current-space prediction, not Faraday's law.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-physical-circuits.png
   :alt: Most longitude-ring voltages move closer to zero, but the 100 km remote circuit moves further from zero at both angular field cutoffs.

   Parent (193) and freely re-solved (202) rates on the same drive.
   The remote 100 km circuit gives −54.62 → −76.89 mV at toroidal
   degree 208 and −21.66 → −45.27 mV at 384. The change is similar
   at both cutoffs; the absolute reading is not. The 500 km circuit
   gives +2.90 → +4.01 mV at degree 208.

What causes the change on the remote circuit? At the 100 km
footprint, the 193-to-202 increment is **−18.35 mV poloidal** at
degree 208, plus **−3.92 or −5.25 mV toroidal** at degrees 208 or
384. The two changes reinforce each other. Re-solving the parent
with just the three smooth closed-FAC responses already takes
the longitude-ring RMS from 16.91 to 9.87 mV, but the finer remote
circuit from −21.66 to −40.54 mV. Releasing just the three added
cell responses instead gives 16.58 and −21.25 mV. Tying the three
families to one response per drive gives 9.34 and −45.86 mV.
The trade-off is present before the nine amplitudes are independently
freed; it is not caused by the extra cell responses in isolation.
These are new coupled solves, not additive percentages of a voltage.
The native poloidal degree-96 / chart-toroidal field on the very same
100 km circuit gives −21.22 → −44.83 mV. Its poloidal and toroidal
changes are −18.354 and −5.261 mV; the independent geographic
degree-208/384 field gives −18.352 and −5.255 mV. The change in the
*total* differs by just 0.0085 mV. Agreement between these two
measurements on the saved rates rules out attributing the 23.6 mV
deterioration solely to a change of observer. It does not say what
would happen if the magnetic work used to compute the rates changed.
For the 193-pattern parent, the 24 measured magnetic fields bound
that experiment: after **all 193 amplitudes** readjust to the finer
toroidal work, its signed degree-208/384 voltage lies between
−21.75 and −21.46 mV (rounded outwards). The same fields alone
cannot certify 202: on the native mesh they already miss the
193-to-202 ring change by 16.01 mV RMS. The comparison must include
the magnetic field of the newly solved change. Its three columns
are formed from the actual current increments for the three drives,
not chosen from any circuit measurement.
:download:`193-pattern ring and remote bounds from the same work equations <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-24-field-remote-probes.npz>`;
:download:`control retaining only those same fields on 202 currents <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-24-ancestral-fields.npz>`.
:download:`All family subsets on both rings and the fixed geographic probes <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-current-family-comparison.npz>`.

Is the remote deterioration mathematically required to improve
the rings? **No.** Keep the 193 parent equations and allow arbitrary
amplitudes for the nine released responses. On the original fixed
drive the lowest possible ring RMS is 3.51 mV if the fine 100 km
voltage must stay at its parent value, or **4.37 mV** if it must be
zero. Both are below the actual 9.17 mV. These are diagnostic minima,
not solutions of the nine additional work equations.

Conversely, how far is the *physical* 202-pattern rate from such a
change? In these nine directions, merely restoring the parent probe
voltage requires a rate change of at least **28.7%** of the magnetic
work norm of the physical 193-to-202 increment; canceling it requires
**55.0%**. This second minimization does not constrain the rings.
For a probe row :math:`g` and the work matrix :math:`M` of these
nine equilibrated responses, the minimum norm for a voltage change
:math:`\Delta V` is :math:`|\Delta V|/\sqrt{gM^{-1}g^T}`.
Using the single-family fields to replay the actual full solve gives
every fixed-drive probe to within 0.00013 mV. Thus the mismatch
is neither forced by the available voltage directions alone nor
correctable by roundoff in the solved rates. This does not establish
which rates the continuum work equations would select.
:download:`Constrained ring minima, magnetic work distances and replay checks <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-remote-response-limits.npz>`.

On 44 closed Ampère contours, the peak current defect relative to
the peak enclosed current on the 202-pattern rate falls from 7.72%
to 1.76%, 0.356% and 0.287% as the observing mesh goes from 96 to
160, 192 and 224 meridional intervals. On the same drive the
independent poloidal source and volume work of parent and increment
agree to :math:`1.6\times10^{-15}` in relative matrix norm. Rebuilding
the field changes the solve's increment self-work by
:math:`3.7\times10^{-8}` relative. The parent/increment mutual
differs by 0.117% of that small mutual term, or
:math:`3.8\times10^{-7}` of the geometric mean of the self-works.
These are work checks on a switch **rate**, not an energy balance
of a time history.

:download:`Signed ring observations and blind prediction replay <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-two-ring-physical-check.npz>`;
:download:`independent geographic Faraday probes <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-Faraday.npz>`;
:download:`Ampère and volume/sheet currents <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-matched-Ampere.npz>`;
:download:`independent poloidal rate work including the cross term <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-physical-poloidal-energy.npz>`.

.. _igrf-narrow-footprint-work:

Which part of the 100 km circuit is actually tested?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The closed, charge-balanced test current receives no work from the
applied upper gradient. The work of its magnetic rate should therefore
vanish, whether the footprint is smooth or narrow. Project the two
current lobes in traced apex radius and longitude, **not their
voltage**. Then compare their work with that of the original physical
circuit on exactly the same solved rate and drive. The geographic and
native archives have different path orderings; the two lobe centres,
widths and return spacing match exactly when aligned by circuit.

At 193 current patterns the smooth projected 100 km test gives
**+36.74 mV**. Including all 15 finer FAC patterns in the density
projection gives **+37.31 mV**. Their applied work is zero, but these
are independent tests, not work equations imposed on the 193 trial
amplitudes. The actual circuit gives **−21.22 mV** in the native
field and **−21.66 mV** in the independent geographic degree-208/384
field. The native-minus-projected difference is **−71.63 mV
poloidal and +13.10 mV toroidal**. In contrast the projected and
native readings agree to 0.23 mV on the 250 km central footprint and
0.50 mV on the 500 km remote footprint. The two remote centres have
the same longitude but different apex radii; this is not a controlled
experiment in aperture width alone.

The 100 km width is the local half-maximum footprint convention on
the first ionospheric leg, not the loop length. Its two lobe centres
are 714 km apart on that leg and 637 km apart on the conjugate leg.
The complete apex support ends at 1.48642 Earth radii; the separator
is at 1.5. Keeping this centre and return spacing, the largest
unclipped width is just under 145.02 km. A 250 km footprint at this
centre would mix field lines with different endpoint laws. Do not
obtain it by clipping or renormalizing the current.

**Why did improving the current equations make the actual probe
worse?** Write its signed work as
:math:`D(c)=D(\Pi c)+D(c-\Pi c)`, with :math:`c` the compact
physical circuit current. The same density projection :math:`\Pi`
is used on every state. Its target is the bank of smooth currents
and 15 fine FACs, *not* the much smaller 193- or 202-pattern solution
space. No voltage is involved in choosing either projection.

.. csv-table:: Same remote footprint and fixed drive (signed mV)
   :header: "Test", "184 patterns", "193 patterns", "202 patterns", "193 → 202"

   Projected work,−27.67,+37.31,+12.32,−24.98
   Physical minus projected work,−62.24,−58.52,−57.15,+1.37
   Physical circuit on native field,−89.92,−21.22,−44.83,−23.62
   Independent geographic circuit (208/384),−89.47,−21.66,−45.27,−23.61

Thus at 193 the two signed terms partially cancel. At 202 the
projected error is smaller, but it no longer offsets as much of
the negative footprint remainder. The −24.98 mV change consists of
−18.76 mV poloidal and −6.23 mV toroidal in the projected work;
the corresponding changes in the missed work are +0.40 and +0.97 mV.
The new physical current calculation also replays the preceding
poloidal work on all 5,860 tests to relative norm
:math:`3.8\times10^{-15}`. This identifies the cause of **this step's
regression**. It is not a proof that the continuum equations are
inconsistent or that one finer basis resolves the missing work.

As a separate assembly check, pass the remeasured work residual on
the retained 202 currents back through their solved magnetic matrix.
On the finer geographic 100 km probe the resulting change is just
**+0.0022 mV**, compared with the observed −23.61 mV. This is the
response to that residual inside the same trial space, not an upper
bound on unrepresented currents or magnetic-field error.

Separate two approximations to the *test* on the native poloidal
field. At longitude order 80, restoring the true meridional lobe changes
the 193-pattern reading by −29.66 mV relative to the extended projected
current. Restoring all higher longitude orders changes it by another
−41.97 mV. On the 202-pattern rate the latter change is −42.24 mV.
Orders 81–96 supply −41.70 and −41.97 mV respectively; beyond 96 only
about −0.27 mV remains. Doubling the lobe quadrature changes the
direct poloidal integral by less than 0.022 mV. The independent
perimeter integral agrees with it to 0.0018 mV on both rates.
The order-80 cut therefore matters for the **absolute** test, but
its poloidal contribution changes by only **−0.267 mV** across the
re-solve. It does not by itself explain the −23.6 mV deterioration,
nor prove that increasing the trial-current order to 96 will cure it.

The full signed current integral separates longitude and apex effects
in **both** magnetic components. With the true meridional footprint but
only orders through 80, the total is +39.38 mV at 193 and +16.22 mV at
202. Restoring higher orders adds −60.60 and −61.05 mV respectively
(poloidal −41.97/−42.24; toroidal −18.63/−18.82). The full compact
source and the native perimeter then agree within 0.003 mV on both
solutions. Thus the angular truncation misses substantial *absolute*
work but its effect changes by less than half a millivolt between
the two solutions.

Moving the footprint tests whether the regression is intrinsic to
100 km averaging. At apex radius 1.35 Earth radii, keep both lobe
centres and their return spacing fixed. The native 100, 250 and
500 km readings are respectively −31.83, −3.62 and +5.04 mV on
the parent and −21.25, −3.95 and +6.16 mV on the new solution.
Thus the narrow loop improves here even as it worsens at 1.45625
Earth radii. Width alone does not explain the result. Both measurements
average finite areas clear of the separator; this does not rule out
magnetic fields produced nonlocally by the separating current sheet.

There is also a geometric reason to refine both current coordinates.
Integrating the physical current over apex radius leaves the
difference of its two longitude lobes. The extra meridional
redistributions integrate to zero at every longitude; no combination
of those alone can restore a missing longitude return. For this
footprint, 24 → 48 apex cells reduces the relative meridional density
error from 5.45% to 0.32%. Longitude orders through 80, 96 and 112
contain respectively 61.63%, 66.53% and 71.17% of its squared
angular density. These are *not* fractions of the missing voltage:
a relatively small density band can pair strongly with the field.

One can cross the two resolutions rather than taking successive
one-dimensional limits. Measure the poloidal work on every cubic and
Fourier test over the full traced gap, **before** applying the physical
footprint. Subtract the directly integrated compact-source work on the
same rate; zero in this comparison means the *observer* is accurate,
not that the physical Faraday voltage vanishes.

.. csv-table:: Projected minus physical poloidal work on the 100 km circuit (mV)
   :header: "Apex cells", "Traced longitude order", "193 patterns", "202 patterns"

   24,80,+74.37,+74.07
   48,80,+41.01,+41.29
   24,96,+32.30,+31.73
   48,96,−0.69,−0.67
   48,112,−0.94,−0.93

Refining either coordinate alone leaves tens of millivolts. Refining
both brings this contribution within 1 mV on both rates, including at
order 112. The last two rows need not improve monotonically: at order
96 a small positive longitude error offsets part of the negative
meridional error. These are new independent *tests*, not higher-order
currents already released in the magnetic solve.

This projection fixes the current transported between longitudes to
the physical value and minimizes the remaining density error. It is
not an unconstrained least-squares fit of all moments: the integral
of the density is exact, but its work against the radial shape of the
longitude return need not be. The measured work of the *unprojected*
compact source is the reference.

Now include the **toroidal** work from all 191 shells as well. Without
using any footprint, measure every closed-current test through order
112 on both the 24- and 48-cell apex representations. The magnetic
rates and the upper drive have not changed. Only afterward combine
those measured equations to approximate the named footprint.

.. csv-table:: Total signed work on the same rates (mV)
   :header: "Closed-current test", "193 patterns", "202 patterns"

   Smooth (24 cells / order 80),+36.73,+12.24
   Smooth (48 cells / order 96),−23.68,−47.25
   Smooth (48 cells / order 112),−17.08,−40.66
   Complete physical footprint,−21.22,−44.83

The last two smooth tests reproduce the *change* to within 0.05 mV,
despite opposite signs of their absolute errors. At 24 cells / order
112 the 202-pattern *total* even agrees to 0.06 mV, but only because
the poloidal and toroidal component errors are +31.47 and −31.52 mV.
That is not component convergence. On the finer meridional test at
112 they are −0.93 and +5.10 mV. The nonzero work is therefore visible
on admissible smooth currents with zero applied voltage, not merely
in a sub-grid point or the final subtraction of two field observations.

This does not mean increasing the trial longitude order is sufficient.
On the three separate new-rate drives, orders 81–112 account for
5.29–6.45% of the squared work norm in the tested density space;
most remains below or at 80. This is a density norm, not magnetic
energy. The 205-pattern comparison below releases three independent
directions chosen from this band. It retains their meridional and
longitude returns; no measured circuit sets an amplitude.

**Which current directions are missing?** On the 202-pattern rate,
remove the complete coarse apex-profile space in the physical density
norm :math:`L^2(du\,dv)`. At longitude orders 0–32 the remaining
fine-height component alone carries **82.2–87.0%** of the squared
work on the three prescribed drives. Through order 80 the fifteen
retained fine FACs miss over 99.99% of this fine-space work on
every drive mixture. Even allowing *arbitrary* coarse currents, this
missing part accounts for **91.76–95.45%** of the full measured
squared work through order 112. These mixture bounds use the
generalized eigenvalues of the two three-drive work Grams.
They are not percentages of magnetic energy or of one circuit voltage.

Three additional charge-balanced meridional currents span that fine
part on the parent rate, modulo the coarse space. Their amplitudes
are free; including the directions is not itself a Faraday result.
Compare these with the three trial FACs supported only at longitude
orders 81–112, starting from the same parent in each experiment.

**Does the magnetic field resolve the new sources?** For the high
longitude band, keep all 416 source nodes, both traced legs, both
returns and the source quadrature fixed. Reconstruct the poloidal
Green energy through geographic harmonic degree 160. Degrees 1–96
replay the original degree-wise work to :math:`8\times10^{-15}`
relative. Across all three-current mixtures the degree-160 poloidal
self-energy is **17.9–35.6% higher** than at 96. Degrees 153–160
contribute only 0.020–0.043% of the degree-160 energy. Signed source
work and integration of the volume field agree to
:math:`3.2\times10^{-14}` relative across degrees. The difference
is an angular field truncation, not a defect in the work identity.
This checks the new currents' own magnetic field. Adding only their
missing diagonal block to the solve would not be a consistent
refinement: the old fields and their mutual work also change.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-current-and-field-orders.png
   :alt: Long longitude wavelengths dominate fine-height current-test
         work, whereas degree 96 captures only 74–85 percent of the
         new short-wavelength currents' degree-160 poloidal energy.

   Left: distribution of squared current-test work on the fixed drive.
   Right: extrema of the energy fraction over all mixtures of the
   three added high-order currents. The two axes are different:
   longitude labels the current tubes; geographic harmonics
   represent the magnetic field in space.

**What did releasing the three short-wavelength currents change?**
Retain the upper drive and boundary laws and re-solve all 205
magnetic amplitudes, including the old–new work. On the same switch
rate, the independently reconstructed geographic circuits give:

.. csv-table:: Signed voltages on the predeclared drive (mV); zero is required
   :header: "Circuit and field", "202 parent", "205 longitude", "205 apex height", "208 both"

   250 km represented control (P208/T208),−8.66,−7.38,−66.79,−65.51
   100 km remote (P208/T208),−76.89,+3.52,−192.83,−111.58
   100 km remote (P208/T384),−45.27,+35.08,−162.51,−81.33
   500 km remote (P208/T208),+4.00,+3.31,−58.43,−59.16

On the 100 km P208/T384 circuit the new FACs contribute **+80.625
mV**; all retained currents readjust by **−0.277 mV**. In magnetic
components the change is +53.809 mV poloidal and +26.539 mV toroidal.
The two toroidal cutoffs agree on the *change* within 0.061 mV but
differ on the new *absolute* result by 31.56 mV. On the second fixed
drive the P208/T384 residual gets worse, from −0.842 to −4.571 mV.
Do not promote the near-zero T208 result or the reduced matrix
residual to a physical validation. The 205-pattern Gram is positive
definite; its relative magnetic-equation residual is
:math:`4.6\times10^{-14}`.

The change is small in the *global magnetic norm* without being small
on this circuit. With :math:`H=P+T` from the solve and the
202-pattern rate embedded in the larger space,
:math:`\|\dot b_{205}-\dot b_{202}\|_H/\|\dot b_{202}\|_H`
is **0.0247%** on the fixed drive (0.0146–0.0375% over all drive
mixtures). The same change produces **80.35 mV** on the finer
100 km measurement. A small global rate change cannot replace
the local Faraday check.

**Does releasing the dominant fine-height work fix the discrepancy?**
No. Start again from the 202-pattern parent and instead release the
three finer meridional FACs. The parent voltages replay identically.
On the finer 100 km circuit the new FACs contribute **−569.29 mV**;
the retained fields readjust by **+452.04 mV**, giving a net
**−117.25 mV** change. Raising only the observing toroidal degree
from 208 to 384 changes this *increment* by 1.31 mV; it does not
reverse it. The second prescribed drive goes from −0.84 to +86.45
mV. The maximum over unit-normalized drive mixtures rises from
67.49 to 375.46 mV. The global rate changes by only **0.0938%** in
the native magnetic norm on the fixed drive.

The source-first and field-first calculations of the parent work
on those currents agree within :math:`4.4\times10^{-14}` poloidally
and :math:`2.8\times10^{-8}` toroidally (relative component norms).
New-current self and mutual work from sources agrees with the volume
field within :math:`2.1\times10^{-14}` in both components. This
rules out a mistaken reciprocal coupling of these currents as the
explanation for the large voltage change *at this resolution*.
Representing a large part of the unsatisfied parent equations is
not sufficient to converge independent circuits on the new solution.
The two 205-pattern spaces are alternatives, not successive refinements.

**Do the two missing current families need to be released together?**
Measure the six added fields on the same 416 poloidal source nodes
and 191 toroidal shells, including the mixed magnetic work between
families. Let all 208 rates respond to the original boundary load.
On the two held-out 250 km rings the signed joint change differs
from the sum of the two separate changes by only **0.14 mV RMS**.
To attribute it, write the observed voltage change as
:math:`(R_a-R_0H_{00}^{-1}H_{0a})x_a`, where :math:`R` observes the
circuits, :math:`H` is the magnetic work, and subscripts 0 and a denote
old and added currents. This subtraction includes the old currents'
response to *each* family. At the joint rate the apex-height family
changes the sixteen voltages by **185.23 mV RMS**, the longitude
family by **9.52 mV RMS**. The signed changes add before taking the
RMS. Omitting the coupling between these two current families cannot
explain the large change.
Even allowing arbitrary values of the six amplitudes while respecting
the old equations leaves at least **4.30 mV RMS** on this drive and
observer. This last figure is a span bound, not a fitted solution.
The actual solve never uses a circuit voltage to set a current.
Over all nonzero mixtures of the three imposed gradients, at least
27.3% of the parent circuit RMS lies outside this six-direction
response span (27.3–52.4% according to the mixture). This is a limit
of these directions at this field resolution, not a lower bound for
every possible FAC trial. For physical scale, the poloidal and toroidal
voltages are each about 5.3 V RMS on the fixed drive: the signed defect
grows from **0.17% to 3.44%** of their pooled RMS from parent to joint.

A :download:`reciprocal calculation on the longitude-only release
<../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-205-free-longitude-return-independent-two-ring-check.npz>`
interchanges source and test for the new FACs' toroidal field at all
sixteen sites; the retained-current rows are shared. The forward and
reciprocal toroidal voltages agree within :math:`3\times10^{-11}` mV
on the three coordinate drives. This tests assembly, not the accuracy
of the common shell mesh.

For a separate direction check, take the existing eight matched
height/longitude pairs, not new sites chosen from the residual.
Their poloidal fields can be tested two ways: with the curved
perimeter, or with the work on the bounded FAC pair defining that
footprint. On the parent the two readings differ by **0.0109 mV RMS**
in height and **0.0083 mV RMS** in longitude. For the contribution
from the six added currents at the joint rate, the respective
differences are **0.000013 and 0.000017 mV RMS**. This component
check does not establish the total Faraday voltage.

The completed reciprocal current measurements on all 191 shells give
the following totals (poloidal plus toroidal; zero is required). Each
row uses the same eight sites and the same independently specified
250 km footprints in that direction. The separate repeat control is
excluded. No measurement enters the rate solve.

.. csv-table:: Matched finite-circuit RMS on the fixed drive (mV)
   :header: "Field-line separation", "202 parent", "205 longitude", "205 height", "208 both"

   Apex height,8.81,2.99,135.53,139.00
   Apex longitude,7.76,8.99,169.42,167.33

At the joint rate every site worsens in **both** directions. The RMS
also worsens for every nonzero mixture of the three boundary drives.
The longitude-only release improves height on the fixed drive but
not the longitude RMS; it is not a uniformly better solution. These
are physical current-work tests in the native field representation.
Their parent totals replay the separate curved-poloidal-perimeter
calculation to 0.0111 mV RMS in either direction. For the test
fields' own work, the source and volume Grams agree to
:math:`1.5\times10^{-15}` poloidally and :math:`2.6\times10^{-13}`
toroidally (relative matrix norms).

The same test fields also quantify a representation error. Write
:math:`G` for their physical magnetic work, :math:`W` for their
mutual work with the solved currents, and :math:`H` for the solved
currents' magnetic work. Then :math:`G_\perp=G-WH^{-1}W^T`
is the magnetic norm matrix of the *unrepresented parts of the test
fields*. If :math:`x` is the solved switch rate, any correction that
retains the original equations and cancels these circuits must have
squared magnetic norm at least
:math:`(Wx)^T G_\perp^{-1}(Wx)`. Here work and mutual work use
the same units; convert to volts only when reporting a circuit.
This lower bound concerns a magnetic **rate** in the finite field
representation, not stored energy on a time trajectory. It neither
fits the held-out circuits nor bounds the error from above.

On the joint space, **68.0–93.4%** of each individual test field's
squared magnetic norm lies outside the trial. The parent range was
68.1–93.7%. Large circuit errors therefore coexist with almost no
improvement in the representation of these particular test fields.
The lower bound on the missing switch-rate norm, relative to the
solved rate on this drive, rises from **0.00058% to 0.01054%**.
Neither percentage is a relative voltage error. In particular,
missing part of a test field does not imply a nonzero voltage for
every possible physical solution.

.. _igrf-circuit-source-resolution:

**Can smooth current equations see the physical switch discrepancy?**
Keep the 202-current rate, field and prescribed drive fixed. At eight
sites use both directions of the signed, bounded 250 km FAC pair.
Project only its *source density* onto nested apex cubics and
Fourier phases; keep its longitude return and its charge exactly.
Independently measure the switch field's work on each smooth basis
current, then form their signed sum. No circuit is used in the solve.
The applied upper gradient does exactly zero work on these closed
currents, so their total magnetic work must vanish for an exact switch.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/matched-apex-directions-250km-20261203-complete-FAC-field-signed-switch.png
   :alt: Neither refinement by itself recovers both test directions.
         At 48 apex cells and longitude order 112 the two RMS projection
         errors are 0.24 and 0.29 mV.

   The plotted error is physical minus projected voltage on each
   site, *not* the physical Faraday defect. Signed poloidal and toroidal
   work are summed before the difference or RMS is taken.

At 48 cells/order 112 the smooth equations themselves give **8.65 and
7.76 mV RMS**, against **8.81 and 7.76 mV** on the physical pairs.
The differences are not just small for the chosen drive mixture:
they range from 0.079 to 0.405 mV RMS over the two directions and
three individual imposed drives. At the two coarser source resolutions,
expressing the projected pairs in the original 5,845 coordinates and
applying their independently assembled equations changes no individual
component on any drive by more than **0.00092 mV**.
Thus the discrepancy exists on admissible smooth tests, and is not
solely a failure of the compact-footprint observer. This comparison
does not change the magnetic solve or bound the continuum field error.

**Where is the magnetic representation lost?** Form the *field of the
difference* between each physical test current and its smooth density
projection. Include poloidal and toroidal self and mutual work on the
same 416 Green source nodes and 191 shell nodes as the solve. At 12
apex cells/order 64 the relative squared error is **0.91–5.54%** over
the sixteen physical tests. At 24 cells/order 80 it is **0.30–1.85%**;
even over arbitrary mixtures of all sixteen it is **at most 1.87%**
(largest generalized eigenvalue of the error Gram against the physical
Gram). These are *upper bounds* on the best full-family approximation:
the coefficients were chosen from the physical FAC density, not fitted
to the magnetic field. They are not upper bounds on a circuit voltage.
In contrast, minimizing the same magnetic norm over the 208 retained
currents leaves **68.0–93.4%** on individual tests. Trial compression
therefore accounts for a large loss of representational capacity on
this mesh. It is not necessary to postulate unresolved metre-scale
structure to explain that particular loss.

The toroidal calculation solves directly for the difference, including
its field above the compact current's apex support; its source and
volume error Grams agree to :math:`9.5\times10^{-14}` relative.
Poloidally, a separate Green solve on the two test directions at
the first site reproduces the small difference of the self and mutual
energies to :math:`1.5\times10^{-13}` relative.
:download:`Full and compressed magnetic field errors on the same mesh
<../validation/igrf_interface_transmission_2026-10-24/matched-apex-directions-250km-20261203-complete-FAC-field.npz>`.

The defect is not restricted to compact tests. Take two disjoint
unit-integral interior cubic profiles on the 12-cell grid
(the second and the penultimate) and give their difference a uniform
longitude density :math:`1/(2\pi)`. This is a one-ampere closed FAC
pair. Its boundary work vanishes without a spatial cancellation at
the upper sphere: neither leg meets that sphere. On the fixed drive
its poloidal and toroidal terms at 202 currents are +289.238 and
−290.256 mV. Its net voltage in the 172, 184, 193 and 202 solves is
**−16.68, −7.60, −5.55 and −1.02 mV**, respectively. Two further
order-one tests, a cosine-modulated height pair and a longitude
return on one interior cubic, leave +0.075 and +0.058 mV at 202.
The source-first and field-first measurements of the axisymmetric
test differ by at most 0.000083 mV per component and imposed drive.
This is evidence of large-scale improvement, not of convergence on
every geometry or of an incorrect continuum boundary condition.

:download:`Signed work by apex grid, Fourier order, drive and component
<../validation/igrf_interface_transmission_2026-10-24/matched-apex-directions-250km-20261203-complete-FAC-field-signed-switch.npz>`;
:download:`three explicit broad source densities and independent equation work
<../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-three-broad-FAC-equations.npz>`.

.. _igrf-complete-broad-release:

**A complete broad-current re-solve.** Complete the 12-cell meridional space
first for the longitude mean, then for both phases of order one.
The 6-cell family at these orders is already in the 202-pattern
parent, including the longitude returns. Exact knot insertion leaves
six independent extra cubics at each phase, so the nested sizes are
202, 208 (mean only) and 220 (mean, cosine and sine). The earlier
208-pattern height/longitude experiment is a *different* space.
The new shapes are fixed by geometry; zero work on a newly enforced
equation is **not** an independent success. Observe the same 250 km
pairs in both directions and the finer 100 km geographic circuit
afterwards, and retain the signs and the separate magnetic components.

The low-order release is a control, not a proposed final angular
resolution. The exact Fourier moments of the bounded lobes at these
eight sites put only 2.36–2.96% of the longitude *density power*
in orders 0–1 for height-separated FACs, and 0.0042–0.0083% for
longitude-separated FACs. Through order 80 those ranges are 89.9–96.5%
and 94.6–95.4%. These are fractions of the squared current density in
apex longitude, not fractions of magnetic energy or voltage. The
parent still contains higher-order currents throughout this comparison.

On the same fixed drive, the nested solves give:

.. list-table::
   :header-rows: 1

   * - Measured circuit (mV)
     - Parent, 202
     - Mean added, 208
     - Mean and order one, 220
   * - Eight height-separated, RMS
     - 8.813
     - 8.785
     - 8.652
   * - Eight longitude-separated, RMS
     - 7.760
     - 7.736
     - 7.743
   * - Original and offset rings, sixteen sites, RMS
     - 9.172
     - 9.150
     - 9.147
   * - All 32 sites, RMS
     - 8.748
     - 8.725
     - 8.691
   * - Separate 100 km geographic circuit, signed
     - −45.267
     - −45.285
     - −45.267

The table uses the finer toroidal observer (128 on the 32 circuits,
geographic P208/T384 on the 100 km loop). Switching its 32-site
resolution back to 96 changes no fixed-drive voltage by more than
0.0022 mV. This refines the *observation*, not the work in the solve.
Only six of the sixteen original/offset ring sites improve at 220.
For scale, on that rate the matched height and longitude defects
are 0.38% and 0.22% of the pooled RMS of their two native magnetic
terms. On the 100 km circuit, +3.259 and −3.304 V leave −45.27 mV
(1.38% of the pooled component scale). The exact sum is zero, so a
percentage *relative to the exact answer* would be undefined.
The new poloidal and toroidal self/mutual work agree with volume
integration to :math:`3.3\times10^{-14}` relative or better. On the
parent, reevaluating the separate components against the individual
current equations changes no value by more than 0.000027 mV.

The normalized work matrices have condition numbers near
:math:`1.9\times10^8`, so a small matrix residual on its own would
be weak evidence. As an arithmetic control, form the residual of the
*stored doubles* with exact dyadic products and add three Cholesky
corrections, accumulating the residual updates exactly. For both the
matrix defined by its stored lower triangle and the matrix using all
entries as stored, the largest change on this fixed
drive is **under 0.000005 mV** across all three rates, the 32 native
circuits and the four geographic observations. This rules out linear
solve roundoff at the scale in the table, not error in the magnetic
work being discretized.

There is a limit independent of the amplitudes the solve selected.
Write :math:`H` for the parent work and :math:`B` for its mutual
work with the added fields. Any new amplitudes :math:`y` must change
the parent amplitudes by :math:`-H^{-1}By` to preserve their equations.
The 32 observed voltages can therefore change only in the column space
of :math:`R_{\rm new}-R_{\rm parent}H^{-1}B`. On the fixed drive
the RMS **outside this space** is 7.30 mV for the mean alone and
3.13 mV for all 18 additions, on either observing mesh. The actual
voltage changes agree with this response calculation to 0.000074 mV
per component of the three-drive bank. No amplitude was fitted in the
physical solve. Independently, 67.2–93.7% of each matched test field's
squared magnetic norm remains outside the 220-current trial. For
*any* nonzero mixture of those test fields, the generalized
eigenvalues of the remaining Gram relative to the physical Gram give
a range of 57.92–94.80%. In contrast the explicit full-family source
projection leaves at most 1.87% for any such mixture. This
rejects broad-current enrichment alone on the chosen discretization.
It neither requires a different boundary law nor certifies the rest
of the current family.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-1-switch-held-out-limits.png
   :alt: All three solutions give similar signed voltages at the same
         thirty-two circuits. Several remain ten to twenty mV from zero.

   Same physical drive and finer observer. Symbols are offset
   horizontally for legibility; each triplet measures the same circuit.

:download:`Nested rates and full magnetic work
<../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-1-switch.npz>`;
:download:`matched and geographic measurements
<../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-1-switch-circuits.npz>`;
:download:`original and offset rings on both observing meshes
<../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-1-switch-two-ring-field-resolution.npz>`;
:download:`32-site attainable-space and magnetic test-field bounds
<../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-1-switch-held-out-limits.npz>`.

**Which remaining equations are worth solving?** Extending the same
complete 12-cell redistribution to order eight gives 102 directions,
including exactly the 18 just tested. All have zero upper-load work.
On the *202-current parent*, let :math:`r_m` be the measured work on
the new source shapes of each absolute order and :math:`M_m` their
Gram in squared FAC density :math:`du\,dv`. Orders two through eight
carry **72.1%** of :math:`\sum_m r_m^T M_m^{-1}r_m` on the fixed
drive (68.3–97.2% over all three-drive mixtures). This is a budget
of unsatisfied smooth **source equations**, not missing magnetic energy
or a predicted circuit voltage. Its value is that the next joint
space is justified independently of which circuits it might improve.
The first eight toroidal shells reproduce the old 18-by-18 work and
volume blocks and their perimeter work bit-for-bit. For all 102
directions, source and volume work agree within
:math:`4.0\times10^{-13}` relative on this block. The largest
normalized low/high mutual entry there is 0.0234, not zero: the
longitude orders must remain magnetically coupled. Independently, the
first 20 poloidal source nodes reproduce all 9,408 harmonic
coefficients of each of the 18 retained FACs exactly.
:download:`Complete source family, charge-balanced directions, density
Grams and parent equation work
<../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8.npz>`.

.. _igrf-passive-sector-bound:

**Can the 304-current space make the ring voltage vanish?** No, on the
specified magnetic discretization and fixed drive. This can be tested
*before* the new toroidal self-work is available; no missing term is set
to zero in the solve. All 416 poloidal source nodes are included. The
102-current poloidal source and volume Grams differ by less than
:math:`10^{-12}` of the poloidal energy even for the worst mixture.
The full poloidal mutual work with all 202 parent currents reproduces
the saved 18-column overlap exactly.

There is a separate test of the forcing on these directions. Pair
their physical spectra with the reconstructed total poloidal field of
the parent (original currents, sheets and previously added FACs).
On the fixed drive the difference from the assembled old–new work is
4.1 parts per million of the combined poloidal-plus-toroidal forcing
in the dual norm of the added poloidal Gram. This checks the
*driven parent rate*, not every possible old current or the subsequent
rate. It is not a test of the toroidal self-work.

On these same 416 radial nodes, refine the meridional source
quadrature from 16 to 24 and the longitude quadrature from 384 to 512.
The change in parent forcing is :math:`1.82\times10^{-11}` in that
relative norm on the fixed drive (at most :math:`3.37\times10^{-11}`
on any of the three-drive mixtures). For each matched poloidal ribbon
observer the relative change in its row on the 102 new currents is
below :math:`6.5\times10^{-14}` in the same dual norm. These are
source-integration controls, not changes to the geographic field
degree, the radial resolution, or the complete magnetic solve.

Write :math:`H_o=P_o+T_o` for the parent work and :math:`B` for its
known mutual work with the new currents. Their own poloidal Gram is
:math:`P_n`; the old-to-new toroidal block is :math:`B_T`. The new
currents have zero imposed work. If their amplitudes are :math:`y`,
the old amplitudes become :math:`x_o-H_o^{-1}By`. Positivity of the
toroidal energy implies :math:`T_n\succeq B_T^T T_o^{-1}B_T`: this
right-hand side is the energy of the projection onto the known toroidal
fields. Consequently their reduced work :math:`S` satisfies

.. math::

   S \succeq L=P_n+B_T^T T_o^{-1}B_T-B^TH_o^{-1}B,\qquad
   y^T L y\le f^T y,\quad f=-B^T x_o.

For each nested space the measured :math:`L` is positive definite.
Completing the square encloses :math:`y` about :math:`L^{-1}f/2` in
the :math:`L` norm, with squared radius :math:`f^TL^{-1}f/4`.
The circuit voltages are :math:`v_o+(R_n-R_oH_o^{-1}B)y`.
Projecting this enclosure onto the direction of its voltage centre
gives a conservative lower bound on the RMS of the sixteen held-out
250 km rings; it does not prescribe an amplitude or fit a circuit.

At 208, 220, 256 and 304 currents the RMS floors are **7.82, 7.32,
6.42 and 4.10 mV**, respectively, on both toroidal observing meshes
(96 and 128). All 36 individual enclosures, including four geographic
observations, contain the measured 208 and 220 solutions.
A 4.10 mV floor on these sixteen sites also gives a 2.90 mV floor
over all 32 equally weighted sites even if the other sixteen are exact.
A separate full-coordinate QR calculation gives the same 304-current
floor to within 0.000001 mV. Evaluating the parent ring voltages from
the trial rows rather than its physical currents changes no site by
more than 0.0026 mV on this drive.

The bound is **not** the actual 304-current voltage, nor is it a
lower bound over all possible current spaces or finer magnetic fields.
The separate 100 km P208/T384 circuit has an allowed interval of
−93.29 to +1.44 mV (rounded outwards): it is the *joint ring test*,
not this individual circuit, that excludes zero.

.. _igrf-304-measured-switch:

**What the completed solve actually does.** Integrate the new toroidal
self and mutual work on all 191 native radii. Solve ten nested spaces
with the same upper load. The 16 original ring voltages end at **8.88 mV
RMS**, above the independently predicted **4.10 mV** floor. The other
16 circuits end at **7.77 mV RMS**. On all 32 together the refined
observer gives **8.75, 8.69, 8.51, 8.35, 8.35 mV RMS** at 202, 220, 256,
280 and 304 currents, respectively. The signed site change from 220
to 304 is **1.81 mV RMS**: sixteen sites improve and sixteen worsen.
The separate 100 km P208/T384 voltage moves from **−45.27 to −45.72
mV**. No circuit entered the magnetic solve.

Changing only the toroidal observing mesh from 96 to 128 meridional
intervals changes the 304-current voltages by **0.00043 mV RMS** on
these 32 sites. All three drive columns satisfy the assembled work
equations. The independent source-minus-volume energy is below
:math:`1.36\times10^{-12}` relative on every new-current mixture for
each magnetic part on the same quadrature. Neither comparison is a
bound on errors shared by the two radial integrations.

There is no shortage of adjustable numbers in the simple algebraic
sense: the linear circuit rows with all 102 added amplitudes can fit
the 32 voltages on the fixed drive if the new current equations are
ignored and the parent equations are retained. That is **not** an
admissible solution. The energy bound and the physical re-solve both
exclude such a fit. On the native magnetic field, **53.7–94.6%** of
the squared magnetic norm of a mixture of the 16 matched test
currents remains outside the 304-current trial space (extreme
generalized eigenvalues). This identifies a limitation of the
retained currents, not a contradiction in continuum Faraday induction.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-switch-resolved-circuits.png
   :alt: The residuals on all three circuit groups remain between
         seven and ten millivolts RMS as the number of free currents
         increases. The signed 220- and 304-current voltages vary by site.

   All ten points in each curve are independently observed on solved
   rates. The zero-voltage condition is the same for both directions.
   The scatter compares the same circuit before and after refinement.

:download:`All ten solved rates and work matrices <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-switch.npz>`;
:download:`signed matched and ring observations with coverage
<../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-switch-held-out-limits.npz>`;
:download:`separate geographic observations and matched circuit components
<../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-switch-circuits.npz>`;
:download:`source, volume and energy-enclosure cross-checks
<../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-switch-energy-and-source-audit.npz>`;
:download:`measured ring RMS against its independent energy floor
<../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-switch-measured-ring-convergence.png>`.

:download:`Whole-gap poloidal work, including every old–new mutual term
<../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-poloidal.npz>`;
:download:`independent parent-field and ribbon work on both source rules
<../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-P96-source-rule-check.npz>`;
:download:`native and refined ring observation rows
<../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-ring-rows.npz>`;
:download:`energy enclosures for all nine releases and three drives
<../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-complete-12-cell-orders-0-8-passive-work-bound.npz>`.

:download:`Matched source work, magnetic norms and four switch rates
<../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-208-free-joint-FACs-matched-current-coverage.npz>`;
:download:`curved poloidal perimeter and independent FAC-pair comparison
<../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-208-free-joint-FACs-matched-current-P96.npz>`.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-208-free-joint-FACs-finite-circuits.png
   :alt: All sixteen fixed-drive errors grow in absolute value from 202 to 208 currents. A separate geographic circuit still misses zero at both toroidal observation cutoffs.

   Left: each line connects the same physical circuit before and after
   the joint magnetic re-solve. Right: only the toroidal observation
   cutoff changes between markers; their separation is not an error bar.

:download:`Four free solves, magnetic work and both ring components
<../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-208-free-joint-FACs.npz>`;
:download:`independent poloidal source and volume integrals
<../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-208-free-joint-FACs-poloidal.npz>`;
:download:`fixed geographic observer on the four solutions
<../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-208-free-joint-FACs-geographic-voltages.npz>`.

The new geographic rows include charge returned between longitudes,
not just the meridional current pairs. On the same quadrature they
independently recover the previous fifteen FAC rows to better than
:math:`7\times10^{-15}` relative in each component and case.
Applying those rows to the *new* rates matters. These controls are
for a switched boundary gradient, not a steady or dynamic trajectory.

For the independent solve-field check let :math:`X_0` and
:math:`X_1` contain the parent and released rates for the three
drives. Use the six physical fields :math:`Y=[X_0,\,X_1-X_0]`.
At each radius reconstruct the *sum* of original FACs, separating
sheets and added FACs for each column. The six-by-six poloidal work
:math:`P_\ell(Y)` at each degree includes all mutual terms.
At a chosen cutoff :math:`L`, solve

.. math::

   \left(Y^T T Y + \sum_{\ell=1}^L P_\ell(Y)\right)c = -Y^T U ,

where :math:`T` is the unchanged toroidal work and :math:`U` is the
boundary load. The three parent columns alone reproduce the native
parent rate; all six reproduce the native released rate. On a finer
field these are *restricted* re-solves. A separate calculation using
the original projected poloidal matrix isolates the native replay from
remeasuring its low degrees. The geographic observer is applied only
after solving. In particular no ribbon voltage sets a coefficient.
On each restricted solution also compare the drive work
:math:`-U_Y^T c` with :math:`c^T(P_{\rm volume}+T_Y)c`, where
:math:`U_Y=Y^T U` and :math:`T_Y=Y^T T Y`. The poloidal volume
integral is independent of the source pairing used to find :math:`c`;
the toroidal operator is held fixed. This checks magnetic work on the
switch *rates*, not the energy balance of a time trajectory.

.. csv-table:: Fixed 100 km P208/T384 circuit under poloidal work refinement (mV)
   :header: "Poloidal work", "Parent rate fields", "Parent and longitude-increment fields"

   Original degree 96,−45.2673,+35.0810
   Independent degree 96,−45.2673,+35.0831
   Independent degree 112,−45.2665,+37.0791
   Independent degree 128,−45.2658,+37.4189
   Independent degree 144,−45.2653,+37.5163
   Independent degree 160,−45.2649,+37.5443

The largest standalone energy correction does **not** translate into a
large correction of the loop voltage. Refining 96 to 160 moves the
released result only **+2.46 mV**, away from zero. The last 16 degrees
change it by +0.028 mV. The six-field poloidal source and volume work
agree to :math:`1.7\times10^{-15}` in the normalized magnetic coordinates;
the solved-rate boundary work and independent poloidal volume plus fixed
toroidal work agree within :math:`4.5\times10^{-14}` relative for each
remeasured field. This establishes the outcome in these rate fields,
not convergence of all 205 amplitudes. The projection of the refined
field onto the remaining current *equations* has to be checked too.

The all-current check need not reconstruct 205 separate fields. For
the fixed drive let :math:`S` contain the native parent rate and
the longitude increment. Reconstruct their two physical fields in
degrees 97–160, then test those fields on *every* current, including
the original volume FACs, separating sheets and both returns. This
measures the two full columns :math:`A=W S` of the higher-degree
work, not just its two-by-two restriction :math:`G=S^T W S`.
Independently compare :math:`S^T A` to the source and volume values
of :math:`G`. Positivity gives

.. math::

   W \succeq A G^{-1} A^T.

The right side is the energy of a test field projected onto the two
known fields; the omitted orthogonal energy is nonnegative. Together
with the native magnetic work this gives a lower metric for bounding
the response outside the two measured directions. The target is the
native degree-96 work **plus** this measured tail, not an assertion
that all lower modes or degrees above 160 are exact. The geographic
circuits only observe the resulting rates.

On all 416 radial nodes the two-field calculation in degrees 97–160
reproduces the corresponding combination of the earlier six complete
fields: the summed work Grams differ by less than
:math:`9\times10^{-12}` in coordinates normalized by the two field
norms. Its independent volume calculation agrees with source work
within :math:`1.8\times10^{-15}` on each degree in those coordinates.
These checks establish the two fields being used to test the
remaining equations; they are not the result for all free currents.

Testing all currents on all 34 radial source intervals recovers that
same two-field work to :math:`4.8\times10^{-12}` in field-normalized
coordinates. The resulting full-space bounds on the 100 km P208/T384
voltage are **−130.31 to +38.75 mV** (202 currents) and **−47.10 to
+122.49 mV** (205 longitude currents). Both include zero: the
two-field restricted values cannot decide whether these degrees
remove the discrepancy once every current readjusts.
:download:`Full higher-degree equation actions, bounds and residuals
<../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-205-free-longitude-return-fixed-drive-P160-full-equation-check.npz>`.

For a sharper test write the full finite operator as :math:`L+Q`,
where :math:`L=H_{96}+AG^{-1}A^T` is known and :math:`Q\succeq0`
is the still-unmeasured magnetic work. Use two separate loads:
the imposed drive and the observation functional of the 100 km loop.
Their inverse-response Gram is bounded above by the inverse of
:math:`L` on those loads and below by a Ritz inverse on measured
fields. The positive difference between the two bounds constrains the
*off-diagonal* entry, which is the signed circuit voltage. The extra
work is determined by integrating physical difference fields, not by
subtracting two large magnetic energies. The forward correction uses
only the forcing; the observing field sharpens the uncertainty bound
and never supplies an equation for the current.

On the fixed drive, integrating the four physical residual fields
over the same 34 intervals reduces the voltage enclosures to
**[−46.39, −46.22] mV** (202 currents) and **[+36.13, +36.67] mV**
(205 longitude currents, bounds rounded outwards). Their half-widths
are 0.081 and 0.264 mV or less. The forward update using only the
forcing residual gives −46.29 and +36.26 mV; the decision rests on
the enclosures, not these trial values. The source-work and volume
integrals agree to :math:`1.5\times10^{-14}` relative over the
degree-resolved residual Grams. Neither zero nor loss of the sign
reversal is possible under **this** change to the magnetic work,
even when every amplitude responds. This says nothing about the tail
above 160, different current spaces, or a time history.
:download:`Fields, forward rates, source and volume voltage enclosures
<../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-205-free-longitude-return-fixed-drive-P160-remote-energy-bound.npz>`.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-narrow-footprint-work.png
   :alt: As the projected work moves toward zero, it cancels less of
         the negative work missing from the projection. The physical
         circuit moves farther from zero.

   Left: signed addition, not a partition of squared errors. Right:
   keep the physical meridional lobe and truncate only its
   traced-longitude spectrum on each saved rate.

The separate **work** check keeps all 202 trial currents and refines
the magnetic field from 96 to 128 meridional intervals on all 191
shells. Measuring the three increment fields in addition to the
original 24 already excludes zero on the fixed geographic 208/384
probe (−73.81 to −16.68 mV), but does not settle the change from
the parent. Choose three more directions from the *remaining magnetic
work residual*, with no circuit input. Their measured work, together
with a positive lower bound on magnetic energy, now bounds the effect
of allowing **all** amplitudes to readjust:

.. csv-table:: Full finite-space bounds with the finer magnetic work (mV, rounded outwards)
   :header: "Observable", "193 patterns", "202 patterns"

   Geographic 100 km circuit,−21.75 to −21.46,−45.39 to −45.29
   Sixteen 250 km circuits (RMS on finer perimeters),16.90 to 17.00,9.10 to 9.13

The intervals are disjoint in both comparisons. The signed remote
change is between −23.92 and −23.55 mV; the improvement of the ring
RMS is also real for this finite problem. Neither result is a
continuum accuracy estimate or a full energy check along a trajectory.

:download:`Named circuit geometry and current projections <../validation/igrf_interface_transmission_2026-10-24/named-closed-circuit-current-projections-20261203.npz>`;
:download:`193-pattern current work and both perimeter observers <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-named-circuit-current-balance.npz>`;
:download:`202-pattern named work and perimeters <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-named-circuit-current-balance.npz>`;
:download:`all individual current equations on the 202-pattern rate <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-physical-current-equations.npz>`;
:download:`Measurable effect of the retained work errors on the geographic probes <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-named-circuits-retained-replay.npz>`;
:download:`Paired poloidal work, angular bands and integration controls <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-100km-poloidal-band-work.npz>`;
:download:`Full compact-source work, longitude bands and matched apertures <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-matched-footprint-work-budget.npz>`;
:download:`Independent current work through order 112 <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-closed-order112-field-equations.npz>`;
:download:`Crossed tests in both coordinates and both components <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-crossed-footprint-orders.npz>`;
:download:`New physical currents selected without a circuit <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-blind-closed-longitude-currents.npz>`;
:download:`Fine-apex current directions and their measured coverage <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-blind-fine-meridional-FACs.npz>`;
:download:`Poloidal source and volume energy through degree 160 <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-blind-closed-longitude-poloidal-energy-L160.npz>`;
:download:`205-pattern free magnetic switch <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-205-free-longitude-return.npz>`;
:download:`Alternative free apex-height switch <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-205-free-meridional.npz>`;
:download:`Geographic measurements on the apex-height switch <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-205-free-meridional-geographic-voltages.npz>`;
:download:`Independent geographic measurement rows <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-205-free-longitude-return-geographic-observer.npz>`;
:download:`Geographic Faraday on those same switch rates <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-205-free-longitude-return-geographic-voltages.npz>`;
:download:`Complete degree-wise poloidal work on parent and change <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-205-free-longitude-return-complete-P160-on-parent-and-change.npz>`;
:download:`Restricted re-solves and independent rate-work check <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-205-free-longitude-return-complete-P160-on-parent-and-change-fixed-observer.npz>`;
:download:`27-field bounds <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-27-field-work-check-matched-perimeters.npz>`;
:download:`30-field all-amplitude bounds <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-30-field-work-check.npz>`.

.. _igrf-geographic-crossing-current:

An independent toroidal field on the same free rates
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The native toroidal current test and its circulation share a shell
Poisson solve. A different check starts from the actual signed FAC and
sheet currents crossing each geographic sphere, without using that
solve or any of its work rows. The current follows the traced IGRF
line; :math:`j_r` is its radial *component*, not a radial path.
In audit units (:math:`\mu_0=1`), a radial vector potential gives

.. math::

   -\Delta_\Omega A_r = r^2 j_r,\qquad
   A_{\ell m} = \frac{r^2 j_{r,\ell m}}{\ell(\ell+1)},\quad \ell\ge1.

For a closed footprint let :math:`g_{\ell m}=\int gY_{\ell m}\,d\Omega`
be its signed crossing moments on each shell. Both legs and their
opposite orientations are included. Its toroidal flux is
:math:`\int dr\sum g_{\ell m} A_{\ell m}`. The toroidal field inner
product, *without* a factor of one half, is
:math:`\int dr\sum \ell(\ell+1)[4\pi/(2\ell+1)] A_{\ell m} A'_{\ell m}`
in the real Schmidt convention. Summing the physical sources before
forming this product retains the mutual terms. Neither expression is
the full magnetic energy balance of a trajectory.

On the latest 184 and 193 rates the original geographic source
quadrature at :math:`r=1.32007` reference radii differs from the
twice-refined field by 3.0% in each total field norm and 43.9%
in the norm of their smaller difference. At 1.5 times the source
quadrature the last disagreement is only 0.00031%. Yet changing the
original source rule to the twice-refined one here changes this
shell's contribution to the sixteen fixed-drive voltages by less
than 0.000010 mV RMS on either rate. A local source error in
magnetic energy norm is not the same as a circuit voltage error.
At :math:`r=1.499999` the original rule even overestimates the
local change-field work by a factor of 80.6. No observing loop
in these rings reaches that shell, but it must be included when
integrating magnetic work. These two radii were chosen from
previous source errors; they are not an all-shell estimate.
:download:`Original <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-geographic-jr-L208-s89-source-1-circuits.npz>`,
:download:`1.5 times <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-geographic-jr-L208-s89-source-1p5-circuits.npz>` and
:download:`twice the source integration <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-geographic-jr-L208-s89-source-2-circuits.npz>`
on the same interior shell and footprints.

**Does independent reconstruction preserve the improvement?** On the
same 16 held-out, 250 km circuits and the same fixed drive, the
degree-208 geographic toroidal field with the shared degree-96
poloidal field gives **25.812 to 16.479 mV RMS** from 184 to 193
current patterns. The corresponding native values are 25.622 and
16.907 mV. The new-to-old geographic RMS ratio ranges from 0.250
to 0.837 across all nonzero mixtures of the three drives. Switching
from the native to the geographic field changes the *signed* 193
readings by 2.222 mV RMS; raising geographic degree 192 to 208
changes them by 0.715 mV RMS. Increasing source quadrature by 50%
at degree 208 changes them by only 0.027 mV RMS. Both boundaries
and the physical rates are fixed throughout this comparison.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-geographic-jr-L208-both-rings.png
   :alt: Native and geographic toroidal reconstructions give nearly the same signed departures from zero at sixteen circuit locations for both current spaces.

   At the instant of switching, each closed circuit should read zero.
   Markers compare the same physical footprint and rate, not two time
   histories. The ordinate and footprint locations are common to both
   panels. The current space was selected without these readings.

**Does the same quadrature matter in the solve?** Yes. For the magnetic
work all 191 shells contribute, including those above the observing
circuits. At degree 208, changing source quadrature changes the parent
field by 3.53% of its refined toroidal norm, but the much smaller
184-to-193 field change by **27.06%** of its norm. More than 99.999%
of the squared source-integration difference lies above degree 160
in both cases. On shell 177 the 1.5-times and twice-refined change
fields agree to within :math:`5\times 10^{-10}` of the latter norm.
The integrated refined change-field squared norm is 84.27% of
the corresponding native squared norm; neither is an independent
measurement of the full trajectory energy.

Re-solve on the three parent rates and their three physical increments,
holding the observer fixed at geographic degree 208 and keeping all
mutual work. At work degree 208 the original geographic source rule
gives **63.072 mV RMS**, the refined rule **16.627 mV**. At degree
192 they give 15.702 and 16.498 mV. The 192-to-208 *signed* change
falls from 55.65 to **0.51 mV RMS** on the finer rule. The
parent/increment mutual block accounts for 108% of the signed
source-rule change projected onto the total change; the other
blocks partly cancel it. This identifies a quadrature error in the
geographic work, not in the Faraday law. The native work in the same
six directions gives 16.479 mV RMS on this observer; replacing it
with the refined geographic work shifts individual signed readings
by **8.33 mV RMS**, despite the similar total RMS. The restricted
solve therefore neither proves equivalence of the two work operators
nor eliminates the physical residual.

As a control, increase the integration from 1.5 to twice the original
rule on shells 89, 177, 178 and 179 together, leaving the other 187
and the observer unchanged. These include the two largest individual
contributors to the earlier source-rule shift. Re-solving the six
rate directions moves the sixteen signed voltages by only
:math:`1.32\times10^{-7}` mV RMS (largest site below
:math:`4\times10^{-7}` mV). This checks the already refined work
at those four shells, not convergence of the full magnetic operator.
An earlier control inadvertently used a fourfold released-FAC rule on
two of the shells. The repeat below verifies the actual angular rules
on all four: (15, 576) to (20, 768), with no change elsewhere.
:download:`Both rings on the refined geographic field <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-geographic-jr-L208-both-rings.npz>`;
:download:`both rings on the original source rule <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-geographic-jr-L208-native-source-both-rings.npz>`;
:download:`shellwise current charge and full toroidal products <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-geographic-jr-L208-source-rule-energy.npz>`;
:download:`six-direction re-solves and mutual-work attribution <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-geographic-jr-L208-six-rate-work.npz>`;
:download:`uniform four-shell substitutions <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-geographic-jr-L208-four-shell-uniform-2x.npz>`
and :download:`their executed source and input hashes <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-geographic-jr-L208-four-shell-uniform-2x.json>`.

.. _igrf-matched-ribbon-directions:

Does the result hold in both mapping directions?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The preceding rings vary longitude at fixed apex radius. A finite
loop can instead join field-line bundles at different apex radii and
the same longitude. Both are lower-to-lower circuits; the ideal
field-line voltage and the increment in the lower electric work
vanish at the switch in **both** directions. An apex-separated
circuit does not carry current along a radial conducting line.

At eight longitudes use the same midpoint (apex radius 1.35),
the same transported 250 km footprint, and exactly 500 km
great-circle separation between centres on the first ionospheric leg.
Match the distance by varying each traced coordinate separately,
without clipping either lobe at the separator. The full supports
remain inside apex radii 1.213–1.487; opposite-footpoint separations
range from 322 to 580 km. The local chart directions need not be
orthogonal (72–114 degrees here). No field or voltage chooses these
pairs. Keep one original control out of every site statistic.

.. csv-table:: Eight matched sites, original fixed drive; mV RMS
   :header: "Footprint separation direction", "184 patterns", "193 patterns", "Signed change of rate", "Signed 192-to-208 change on 193"

   Apex height,18.40,19.13,7.64,8.82
   Apex longitude,18.25,11.87,24.73,0.43

The entries combine the physical poloidal perimeter at degree 96
with the independent geographic toroidal field at degree 208,
integrated on all 191 shells. The new-to-old RMS ratio spans
0.353–1.301 across the three applied drives for the apex-height
circuits, versus 0.206–0.848 for longitude. Thus the longitude
improvement is not a result for both components of the mapping.
The 193-pattern height residual is 0.85% of the pooled RMS of
its cancelling poloidal and toroidal terms (2.256 and 2.259 V);
longitude gives 0.34% (both 3.450 V). These percentages describe
the cancellation, not an independently known error bound.
Increasing the footprint integration from order 24 to 32 moves
either direction by less than 0.00055 mV RMS. Measuring poloidal
work with the curved test FACs rather than the perimeter changes
either direction by less than 0.011 mV RMS. Refining the source
integration at degree 208 changes the signed 193-pattern voltages by
0.0335 mV RMS for height and 0.0275 mV for longitude. These controls
are not bounds on unresolved angular modes or on radial integration.

Where does the 8.82 mV cutoff change occur? Sum degrees 193–208 on
each radial block before adding any voltages across the eight sites.
The blocks wholly below 1.12 Earth radii account for **111% of the
signed change** on the height circuits: the rest partly cancels it.
Here each block's share is its eight voltages dotted with the total
change, divided by the squared norm of the total. These are not
fractions of magnetic energy. The observed change therefore does
not originate predominantly at the upper boundary. Radial location
alone does not identify which physical currents produced the field.

Isolate the two separating sheets by integrating their signed line
currents on the traced curves. Their positive-degree vector potential
agrees with the normal projection of the full 3-D current Jacobian at
radius 1.061 (relative difference below :math:`4.4\times10^{-14}` in
the 193–208 band for each of the six rates). On the 193-pattern
height circuits, the sheet and remaining currents give **10.22 and
16.97 mV RMS**, respectively, over all 191 shells. Their signed sum
is 8.82 mV RMS; their eight-site vectors have cosine −0.907. On the
longitude circuits the corresponding values are 2.25, 2.11 and
0.43 mV (cosine −0.983). Replacing only the sheet by a cutoff-free
field at both degrees would leave the **16.97 mV** height change, not
eliminate it. This is an attribution on fixed solved rates, not an
argument for removing a current or an estimate of the tail beyond 208.

An independent chart-based surface Poisson calculation on both
current families tests the attribution without a geographic cutoff.
On the first 16 matched shells (radii 1.02053–1.05020), the
193-pattern height voltages from 96 and 128 meridional panels differ
by 0.00031 mV RMS. Geographic degree 192 differs from the 128-panel
field by 6.65 mV, degree 208 by 1.83 mV. In longitude the corresponding
geographic differences are 0.23 and 0.53 mV: not both directions
improve monotonically. These are *toroidal contributions on those
same shells*, not whole-gap Faraday errors.

Changing the poloidal solve and changing the poloidal observation
are also different experiments. Re-solve the same three boundary
loads at seven poloidal degrees (64 through 96) on each of four
current spaces (184, 187, 190 and 193 patterns). Pair the resulting
rates with the curved test currents on these same sixteen circuits,
keeping every signed voltage. On the *actual* saved 184 and 193 rates
the curved-current and independent perimeter readings agree to within
0.023 mV RMS on the fixed drive at every measured degree.

.. csv-table:: Poloidal contribution alone, degree 92 to 96; signed site changes in mV RMS on the fixed drive
   :header: "Current patterns and direction", "Re-solve, observe both at 96", "Remeasure the degree-92 rate", "Change both together"

   184 / height,0.191,1.852,1.865
   184 / longitude,0.224,1.210,1.219
   193 / height,0.179,2.061,2.043
   193 / longitude,0.257,1.469,1.481

Thus the last measured *poloidal* increment is primarily in the field
used to read the circuit, not in the response of the currents to a
re-solve. The entries are RMS norms of signed changes; they do not
add as scalars. They are not changes in the total Faraday residual:
the toroidal contribution must be evaluated on each of the same
re-solved rates. Nor do the last two degrees bound the unmeasured
poloidal field above 96.

:download:`Poloidal readings on all 28 re-solves and signed perimeter checks on both actual rates <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-matched-directions-crossed-P.npz>`.

For the **actual 184 and 193 rates**, independently reconstruct the
poloidal field up to degree 144 on all 34 source intervals. Across
both directions and both rates the shared degree-0–96 field changes
by at most 0.00025 mV RMS. The new modes are not negligible: on the
193 rate degrees 97–144 contribute 6.50 mV RMS in apex height and
2.81 mV in longitude. The last band (129–144) contributes 0.496 and
0.064 mV. These are RMS values of signed additions, not differences
of two RMS values or a bound on the unmeasured tail.

With the same geographic degree-208 toroidal field, the degree-144
total goes from **16.30 to 17.03 mV** in height and **18.08 to
13.61 mV** in longitude (184 → 193). Repeating with the 128-panel
native toroidal field instead gives **13.78 to 15.70 mV** and
**17.70 to 13.56 mV**. Thus the direction-dependent trend on these
two particular rates survives both changes of observer, although
the absolute readings still differ. This is *not* a degree-144
magnetic-work re-solve, nor an observation of the 202-pattern rate.
:download:`Poloidal work by degree and physical source, with both rates and common-mode checks <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-matched-physical-P144-Q32.npz>`.

Reconstructing the toroidal field on **all 191 shells** with the
96-panel field-line chart also gives a total voltage for each of
those 28 solves. With the field measurement held fixed (degree-96
poloidal, 96-panel toroidal), the 193-pattern degree-92-to-96
change is 0.454 mV RMS in height and 0.369 mV in longitude; changing
both the poloidal solve and its measurement gives 2.102 and
1.541 mV. Across all seven matched degrees, 184 → 193 improves
the longitude RMS and worsens the height RMS on the fixed drive.
For the *actual* 193 → 202 rates, both directions improve on
this mesh: **16.50 → 8.81 mV in height** and **11.85 → 7.77 mV
in longitude**. Across all three-drive mixtures the 202-to-193
height RMS ratio ranges from 0.185 to 1.680, while longitude
ranges from 0.165 to 0.801. Thus the fixed-drive height improvement
does not hold for every drive even at the same field resolution.
:download:`Whole-gap voltages on the crossed solutions at the 96-panel field mesh <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-matched-directions-crossed-native-T96.npz>`.

Refining just the native toroidal observation from 96 to 128 panels
on all 191 shells changes the signed fixed-drive readings by at most
0.00079 mV RMS in height and 0.00019 mV in longitude, across the
28 re-solves and the actual 193 and 202 rates. Both meshes give
the same two-direction RMS values quoted above to 0.01 mV. By
contrast, geographic degree 208 differs from the 128-panel field
on the 193 rate by 5.82 mV in height and 1.19 mV in longitude.
A small change within one field representation is not a bound on
its difference from an independent field. Neither operation
refines the poloidal field above degree 96.
:download:`Crossed re-solves on both native meshes <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-matched-directions-crossed-both-fields.npz>`;
:download:`physical two-direction circuits at 193 and 202 <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-193-20261203-202-free-matched-two-direction-Faraday.npz>`;
:download:`geographic and native toroidal contributions on exactly the same shells <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-matched-directions-native-geographic-all191.npz>`.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-matched-directions-Q32.png
   :alt: Absolute height-circuit residuals are sensitive to the toroidal cutoff, while the difference between the two rates is much less sensitive.

   The higher cutoff moves the absolute height-circuit voltages on
   both solutions in almost the same way. It moves their signed
   difference by only 0.033 mV RMS (longitude: 0.012 mV). The
   right-hand comparison uses signed changes at each site before RMS.

There is a physical distinction in the test currents. A longitude
pair has zero longitude mean at every apex height. A height pair
has a zonal current at one height and an equal return at the other:
conservation excludes a *net* source, not this redistribution.
Project each pair's signed density, including its mean, onto the
existing closed-current tests and evaluate their magnetic work
without using the circuit results. All projected upper loads vanish.
On 193 currents the zonal part of the smooth tests gives 3.41 mV RMS
for height pairs and exactly zero for longitude pairs. It is not
the entire discrepancy. Including the released FACs, the projected
tests predict the 184-to-193 change to **2.05 and 1.90 mV RMS**
respectively, but miss the *absolute* 193 voltages by 6.68 and
6.71 mV. Do not replace the physical loops with their projections.

:download:`Geometry, both lower-leg separations and chart angles <../validation/igrf_interface_transmission_2026-10-24/matched-apex-directions-250km-20261203-footprints.npz>`;
physical results at footprint orders
:download:`24 <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-matched-directions-Q24.npz>` and
:download:`32 <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-matched-directions-Q32.npz>`;
:download:`coarser current integration at order 32 <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-matched-directions-source1-Q32.npz>`;
:download:`signed voltage by radial block at degrees 193–208 <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-matched-directions-radial-192-208.npz>`;
:download:`sheet and total voltages on all shells <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-matched-directions-sheet-band-q1024-all.npz>`;
:download:`sheet check against the 3-D Jacobian <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-matched-directions-sheet-Jacobian.npz>`;
:download:`both angular field methods on the first 16 shells <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-matched-directions-native-geographic-first16.npz>`;
:download:`charge-preserving current projections <../validation/igrf_interface_transmission_2026-10-24/matched-apex-directions-250km-20261203-current-projections.npz>`;
their work on
:download:`184 <../validation/igrf_interface_transmission_2026-10-24/closed-bands-at-172-20261203-184-free-matched-directions-current-prediction.npz>` and
:download:`193 currents <../validation/igrf_interface_transmission_2026-10-24/closed-families-at-184-20261203-193-free-matched-directions-current-prediction.npz>`.

Earlier geographic-field controls
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Keep the actual 96- and 99-pattern rates fixed. Vary geographic
degree, quadrature for the source currents, and quadrature for the
observing footprints separately. The eight primary and eight staggered
250 km circuits are distinct from their shared represented control.
The control also has an existing geographic degree-208 measurement
from the reverse (test-field-first) calculation. For each fixed drive
compare signed site-by-site voltages before taking RMS. Small changes
in that RMS alone need not mean small errors in the field energy.

On **all 191 shells**, the degree-208 toroidal voltages differ from
the native field by **2.13 mV RMS** on the original ring and **2.43 mV
RMS** on the staggered ring (96-pattern rates). Increasing footprint
quadrature from 20 to 32 changes no fixed-drive site by more than
0.096 mV. The 96-pattern primary RMS from degree 192 to 208 is
150.94 to 151.63 mV; the native result is 150.86 mV. Thus the main
switch residual persists with a different toroidal reconstruction.
The 250 km circuits only cross 155 of the 191 shells; all 191 are
needed for the energy, even where the test source vanishes.

For the fixed drive the degree-208 **toroidal energy of the parent**
is 1.44% below the native value. This does not certify the much
smaller field change when new currents equilibrate. On shell 177,
at the same physical current change and degree, the native source
integration overestimates its geographic toroidal energy by a factor
of about 517 compared with twice the source quadrature; increasing
the integration by 50% already reproduces the twice-refined field
there to better than :math:`2\times10^{-8}` in relative energy norm.
On shell 89 the analogous native excess is 12.0%; 50% and 100%
refinements agree to :math:`1.5\times10^{-5}` in field norm.
These are **local** errors of the geographic source integration, not
errors of the trajectory energy or the native magnetic solve.

The two local errors have different causes. Keep the degree (208),
the currents and the shell radii fixed, and increase the meridional
and longitudinal integration rules one axis at a time. On shell 89,
refining **only longitude on the cap currents** removes 87.9% of
the total source-integration difference in the field-change norm;
refining only the meridian has no measurable effect. On shell 177
the broad cap currents instead require meridional integration.
Correcting only that axis leaves 9.23% of the original difference;
the remainder comes almost entirely from longitude integration on
localized cap currents. These percentages refer to field differences,
with the physical toroidal energy inner product, not to percentages
of total magnetic energy. Correcting the seven-metre shell by itself
changes the *integrated* change-energy by just 0.023% of its original
value. It is not a reason to introduce metre-scale dynamical cells.

Does this source error explain the failed Faraday test? On the same
96- and unit-load 99-pattern rates, increase the source integration
by 50% everywhere, leaving the geographic field at degree 208 and
the footprint quadrature at 32. The geographic primary voltages are
now **151.62 and 142.71 mV RMS**. Relative to the original integration,
the signed eight-site voltages change by only **0.016 mV RMS** on
either state; on the staggered ring the change is **0.035 mV RMS**.
Even the worst linear combination of the three drives changes by less
than 0.025% of the refined voltage-vector norm on the primary ring
and 0.27% on the staggered ring. This separates a real source
integration error from the much larger finite-circuit error; it
does not certify the magnetic work used in the solve.

Over all 191 shells, the source-integration change is **3.51%** of
the refined parent toroidal field norm, but **23.64%** of the much
smaller field change when the FACs are released (fixed drive).
Measure the latter by differencing the geographic current spectra
*before* squaring. Over 99.999% of its source-integration difference
power is above degree 160. Its degree-208 squared norm relative to
the native field changes from **1.011 to 0.957**; the original near
agreement was not evidence of energy convergence.
:download:`Refined fields on both rings <../validation/igrf_interface_transmission_2026-10-24/geographic-jr-96-99-L208-20261127-full-source-q1p5-ring-balance.npz>`;
:download:`signed work by degree and shell <../validation/igrf_interface_transmission_2026-10-24/geographic-jr-96-99-L208-20261127-source-work-by-radius-20261203.npz>`.

.. _igrf-toroidal-mutual-work:

**Does the error matter when the currents are solved?** Take the
three parent rates and their three changes on releasing the FACs.
On this six-dimensional space the native work reproduces the full
99-pattern solution on every prescribed drive. Now replace just its
toroidal work with the independent geographic calculation; keep the
poloidal work, upper-boundary voltage and degree-208 circuit observer
fixed. After this substitution it is a *restricted* re-solve, not a
new solution in all 99 directions.

.. csv-table:: RMS of signed site-by-site changes when increasing work degree 192 to 208 (mV)
   :header: "Geographic source integration", "Primary ring", "Staggered ring"

   Original,263.75,165.92
   Refined,2.31,1.70

This is a real numerical instability in the original geographic work,
not an instability of the measured flux at fixed currents. To locate
it exactly, let :math:`a_0,a_1` be the two solutions under a common
load, :math:`P` the fixed poloidal work and :math:`T_0,T_1` the two
toroidal works. Solve
:math:`(P+T_1)(a_1-a_0)=-(T_1-T_0)a_0` separately for the parent
self term, the **two mutual terms together**, and the change-field
self term. The signed voltage contributions add exactly; their RMS
values need not. At degree 208, changing the geographic source rule
shifts the primary-ring voltage vector by **347.14 mV RMS**; the
mutual term contributes **355.70 mV RMS**, partly cancelled by the
self terms. Comparing native work with refined geographic work also
gives a **170.93 mV RMS** signed change, **99.1%** of its projection
along that change coming from the mutual work.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/toroidal-work-convergence-six-rates-20261203.png
   :alt: The primary-ring voltages stabilize between degrees 192 and 208 after refining the source integration, but their RMS remains about 153 mV instead of zero.

   Each point is a re-solve on the same physical rate span. On the
   right, difference the signed voltage at each site *before* taking
   the RMS. A stable voltage on the left need not be the correct one.

The refined degree-208 residual is still **152.53 mV RMS** on the
primary ring and **101.50 mV** on the staggered ring, against zero.
The improved degree comparison is not proof that all higher degrees,
the native work or the full current equations are converged.
:download:`Restricted re-solves, signed mutual terms and shell contributions <../validation/igrf_interface_transmission_2026-10-24/geographic-jr-96-99-L208-20261127-signed-work-transfer-20261203.npz>`.

The signed contribution of each physical shell sums to the same
degree-208 change. The two largest individual contributions on both
rings are from radii 1.4999707 and 1.4998289, just inside the upper
boundary; other shells partly cancel them. As a further test, replace
the refined source rule by twice the original rule on those two shells,
the two earlier control shells, and two interior shells. Re-solving
with all six substitutions moves the primary/staggered voltages by only
**0.00343/0.00164 mV RMS**. That checks sensitive locations without
claiming a twice-refined result on all 191 shells.
:download:`Six-shell substitutions and signed voltages <../validation/igrf_interface_transmission_2026-10-24/geographic-jr-96-99-L208-20261127-six-shell-source-verification-20261203.npz>`;
:download:`input hashes and executable replay recipe <../validation/igrf_interface_transmission_2026-10-24/geographic-jr-96-99-L208-20261127-six-shell-source-verification-20261203.json>`.

**Why can the geographic and native work disagree on a single shell?**
Project the native toroidal streamfunction into exactly the same
geographic harmonics as the independent crossing current. Compare
its coefficients with :math:`r^2 j_{r,\ell m}/[\ell(\ell+1)]`
*before* forming work. The native work minus the projected native work
isolates the omitted angular scales; the remaining difference is
between fields inside the same band. Both use the same physical rates
and radial weight. Neither changes the load or re-fits the currents.

At :math:`r/R_E=1.452567` the primary-ring signed work difference
from this shell is 7.4205 mV RMS through geographic degree 208.
Only **0.00021 mV** comes from the difference inside that band.
At :math:`r/R_E=1.499971` it is 0.3512 mV, again almost entirely
outside the common band. Sampling the native field at 576 and then
768 longitudes, with meridional order 10 and then 12, resolves this
split. The known geographic field :math:`Y_{10}+Y_{20}` is recovered
to relative gradient error below :math:`6\times10^{-12}` on both
spheres. These are two shell contributions in the six-direction work
comparison, **not** an explanation of the entire 169-pattern voltage.
:download:`Interior shell: both fields in the same modes <../validation/igrf_interface_transmission_2026-10-24/geographic-jr-96-99-L208-20261127-interior-cross-work-20261203-common-modes-v768-q12.npz>`;
:download:`near-grazing shell <../validation/igrf_interface_transmission_2026-10-24/geographic-jr-96-99-L208-20261127-grazing-cross-work-20261203-common-modes-v768-q12.npz>`.

Repeat the field test on the **actual 169-pattern rate**, including
the readjustment of the 102 parent currents. Through degree 208,
the two toroidal fields differ by **0.00849%** and **0.00779%** of
the total native field norm on these two shells (fixed drive). The
near-grazing shell still puts about 20% of the **energy of the small
change** above that cutoff; this is not 20% of the total field energy.
To measure the effect on the observable, project the original
169-pattern work onto the parent rates and their changes. It reproduces
the native held-out voltages within :math:`2\times10^{-7}` mV RMS.
Substitute the two independently computed toroidal shell works, leaving
the other 189 shells, all poloidal work, the drive and the observer
unchanged. The six-direction re-solve gives **80.55 mV RMS**, against
the original **79.48 mV**. Refining the source rule from twice to
2.5 times the original and independently resampling the same native
field changes the eight signed voltages by **0.00017 mV RMS**.
This does not bound substitutions on other shells or changes outside
the six solved directions. It rules out those particular shell
corrections as a cure within this test.
:download:`Two-shell substitutions on the 169-pattern rate span <../validation/igrf_interface_transmission_2026-10-24/complete-six-apex-cells-m8-20261127-102-169-shell-field-20261203-work-impact.npz>`;
:download:`refined source and observation rules <../validation/igrf_interface_transmission_2026-10-24/complete-six-apex-cells-m8-20261127-102-169-shell-field-20261203-work-impact-fine.npz>`.

Repeat on the **169-to-172** rates at radii 1.284839 and 1.320068.
Project the native field at 576 longitudes and meridional order 10;
integrate the geographic sources at 1.5 times their original rule.
In the common geographic degrees through 208 the field difference
on the free rate is 0.00359% and 0.00434% of the native toroidal
field norm. On the smaller change field the relative differences
are 0.0697% and 0.0618%. On the parent and change span, restricting
both shells to those degrees moves the signed sixteen-site voltage
by 0.00366 mV RMS; substituting the independent field **within**
those degrees moves it another 0.0000033 mV RMS. These two shells
do not explain the 48.15 mV residual. This is not an all-shell bound.
:download:`Primary-ring substitutions <../validation/igrf_interface_transmission_2026-10-24/closed-work-at-169-20261203-172-free-two-shell-primary-work-transfer.npz>`;
:download:`staggered-ring substitutions <../validation/igrf_interface_transmission_2026-10-24/closed-work-at-169-20261203-172-free-two-shell-staggered-work-transfer.npz>`.

:download:`Separate cap-axis control, with signed harmonic differences <../validation/igrf_interface_transmission_2026-10-24/cap-source-axis-control-96-99-20261202.npz>`.

:download:`Full geographic field and energy, footprint quadrature 20 <../validation/igrf_interface_transmission_2026-10-24/geographic-jr-96-99-L208-20261127-rings-Q20-balance.npz>`;
:download:`quadrature 32 <../validation/igrf_interface_transmission_2026-10-24/geographic-jr-96-99-L208-20261127-rings-Q32-balance.npz>`;
:download:`twice-refined source on shell 89 <../validation/igrf_interface_transmission_2026-10-24/geographic-jr-96-99-L208-20261127-source-q2-s89.npz>` and
:download:`shell 177 <../validation/igrf_interface_transmission_2026-10-24/geographic-jr-96-99-L208-20261127-source-q2-s177.npz>`.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/resolved-ribbon-FAC-feedback-20261127.png
   :alt: Held and free voltages at eight independent longitudes; three signed mode contributions sum to the measured change, with different cancellations at different longitudes.

   All voltages refer to the same fixed physical drive. The open diamonds
   are measured differences; the bars use the physical current patterns
   and amplitudes selected by the magnetic solve, not a fit to the diamonds.

:download:`96-pattern ring voltages <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-87-plus-three-paired-FACs-20261127-fine-complement-90-free-96-before-and-after-FAC-load-independent-source-row-ring.npz>`;
:download:`independent mode voltages and enclosed currents <../validation/igrf_interface_transmission_2026-10-24/fifteen-FAC-feedback-96-20261127-independent-patterns.npz>`;
:download:`controlled FAC releases <../validation/igrf_interface_transmission_2026-10-24/fifteen-FAC-feedback-96-20261127-ring.npz>`;
:download:`physical mode currents and magnetic work <../validation/igrf_interface_transmission_2026-10-24/fifteen-FAC-feedback-96-20261127-physical-mode-fields.npz>`;
:download:`circulation and enclosed current <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-87-plus-three-paired-FACs-20261127-fine-complement-90-free-96-before-and-after-FAC-load-matched-Ampere.npz>`.

There is also a direct source check on the larger defect in the
balanced and joint solves. Integrating the five original poloidal
test currents at orders 24 and 36 gives the same work against the six
physical field columns; the independently stored order-96 source
overlaps agree to :math:`3.4\times10^{-15}` in relative norm.
Integrating the toroidal field from the combined physical sources on
all 191 native shells reproduces the six-field magnetic work to
:math:`1.1\times10^{-12}` relative; its independent source and volume
integrals agree to :math:`5.9\times10^{-16}` relative. The central
original current then gives **+459.41 and +411.06 mV**, against
**+459.42 and +411.07 mV** from the native perimeters. The largest
of the five original test defects is 649.37 and 617.31 mV,
respectively. These are signed current equations at the instantaneous
switch, not a volume-energy drift. Agreement on one toroidal
representation does not certify its spatial resolution.

:download:`Fifteen-FAC local re-solves and magnetic work <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-87-plus-three-paired-FACs-20261127-fine-complement-90-free-four-neighbours-and-centre-matched-field.npz>` and
:download:`independent voltages <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-87-plus-three-paired-FACs-20261127-fine-complement-90-free-four-neighbours-and-centre-matched-field-Faraday.npz>`;
:download:`twelve-FAC local magnetic work <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-90-driven-responses-four-neighbours-and-centre-matched-field.npz>`;
:download:`twelve-FAC local re-solves and independent voltages <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-90-driven-responses-four-neighbours-and-centre-matched-field-Faraday.npz>`;
:download:`five poloidal current tests at order 24 <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-87-plus-three-paired-FACs-20261127-fine-complement-balanced-coarse-companion-five-original-poloidal-tests-q24.npz>` and
:download:`at order 36 <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-87-plus-three-paired-FACs-20261127-fine-complement-balanced-coarse-companion-five-original-poloidal-tests-q36.npz>`.

Before interpreting the fifteen-FAC response, refine the magnetic work of its fine
currents at fixed physical sources. Comparing their source and volume
work at a single field resolution checks assembly, not truncation.

Holding the three fine current sources, traced geometry, all 416
poloidal radial source nodes and their integration rule fixed, extend
their geographic field from degree 96 to 160. On the balanced drive,
poloidal work is 29.32% of their native self-work. Degrees 97–128 and
97–160 increase the *total* self-work by **0.246% and 0.341%**,
respectively. The latter increase is 0.273–0.640% over the entire
three-current span. The common degrees agree within
:math:`5.4\times10^{-14}` in the norm of their degree-resolved Grams.
This degree correction cannot by itself explain an elevenfold change
in amplitude. Refining the toroidal mesh independently from 96 to
160 intervals changes the same total by **0.0132%**. Refining both
fields changes it by **0.355%** on the fixed drive and **0.286–0.658%**
over all nonzero mixtures of the three fine currents. Source and volume
work agree within :math:`1.1\times10^{-13}` relative in both components
at the higher resolutions. This does not bound their mutual work
against the larger parent field.

As a source-side check, use the nearest Green nodes to radii
1.12, 1.35 and 1.475 Earth radii. Compare the three balanced fine
current spectra separately, weighted by the spherical norm of each
tangential harmonic. Raising the meridional Gauss order from 10 to
16 changes degrees 97–160 by at most 0.00027% in relative norm.
At the worst node, raising 16 to 24 changes them by less than
5e-13 relative. Doubling the 384 apex longitudes gives similarly
small changes. These are source moments on three spheres, not field
errors integrated over the gap.

The pre-existing open cap currents need their own check. Use the 1,695
localized cap current coordinates at the parent, balanced and joint
fixed-drive rates. Integrate their same physical cells with 64, 96 and
128 Gauss nodes per direction. The poloidal reconstruction uses 96;
64 does not resolve their degree 97–160 band. Between 96 and 128
the largest change in that band on the sampled spheres is **0.1941%**.
At that node (1.474844 Earth radii), this is 0.0186% of the cap
spectrum through degree 160; the 128-to-160 change in the high band
is below 7e-13 relative. The corresponding 96-to-128 difference
through degree 96 is below 5e-14 there. This is a real high-degree
source uncertainty; it is not a 0.1941% bound on a signed magnetic
voltage. In particular the open cap currents and their coupling
must not inherit the tighter fine-FAC-only estimate.

Could the small correction nevertheless change the rates substantially?
Use all six measured fields (three raw FACs and their three broad
companions), including their off-diagonal work. Change **only** their
corresponding magnetic block; leave all parent work, mutual work with
the parent, and driving fixed. Allow all rates to readjust. In block
notation the effective new-current work is
:math:`S=D-B^T A^{-1}B`; refining only :math:`D` changes
:math:`S` by the same amount. Across all mixtures this changes the
effective stiffness by at most **0.46%, 0.80% and 0.94%** on the raw,
balanced and joint spaces. The signed fixed-drive voltage changes by
at most **0.31, 2.89 and 4.15 mV** on the three reported footprints,
respectively. In particular the joint 500 km error goes from
**+1078.68 to +1074.54 mV**. The six-current field block cannot account
for the discrepancy through this measured refinement, even after the
parent currents readjust. This is a sensitivity calculation, not a
fully consistent refined-field solve.

There is a scale for the next test. With the native effective matrix
:math:`S` and the readout row :math:`h` after parent equilibration held
fixed, a change in effective FAC forcing obeys

.. math::

   |\delta V| \leq \sqrt{h S^{-1} h^T}\,
       \sqrt{\delta f^T S^{-1}\delta f}.

On the balanced branch, removing its 100, 250 or 500 km voltage by
changing *only* this forcing would require at least **74%, 92% or 65%**
of the native forcing norm, respectively (rounded; each circuit tested
separately). The circuits do not enter the solve. This comparison is
useful for interpreting the independent signed work on the fine FACs.
It is not a bound on changes to the parent equations, readout row or
the whole magnetic form.

**Signed poloidal mutual work, including the parent field.** Reconstruct
the full parent rate (FACs and sheets), the changes to the balanced and
joint rates, and the three fine FAC test fields through degree 160 at
all 416 Green source nodes. For each total rate measure the change in
its three fine-current equations. Normalize by the native parent
forcing, using the same :math:`S^{-1}` norm on those three tests.

.. csv-table:: Change from the solved poloidal field, percent of native fine-current forcing
   :header: "Geographic degree", "Parent rate", "Balanced rate", "Joint rate"

   128, 0.566, 0.349, 0.315
   160, 0.820, 0.521, 0.473

At degree 96 the independent reconstruction replays these work
equations to within 0.000080% of the same forcing. Source and volume
forms agree to :math:`3.0\times10^{-15}` in the norm of the degree-resolved
work matrices. On the balanced rate the measured degree-160
correction shifts the 250 km voltage by **+2.20 mV** under the
native parent response and readout (magnitude bound **2.63 mV**).
Compare the actual **+460.70 mV** error. This excludes the measured
degree correction on these fine FAC equations as its main cause.
It does not test every original-current equation, the toroidal
correction, degrees beyond 160, or a new trajectory.
:download:`All signed poloidal pairings, by degree and solved field <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-87-plus-three-paired-FACs-20261127-fine-complement-balanced-coarse-companion-rate-and-fine-poloidal-work-L160.npz>`.

Floating-point cancellation in the saved solve is too small here,
too. Re-solving :math:`(P+T)x=-U d` at 50 decimal digits from the
saved matrices changed the native voltages by less than
:math:`1.2\times10^{-8}` mV on all three spaces. Independently accumulating
the *geographic* work of all 5,845 original currents and 15 FACs at
50 digits on the saved rates changed the three reported voltages by
less than 0.000025 mV. Neither calculation tests errors already present
in how the magnetic matrices were assembled.

:download:`Independent field refinement of the fine FACs <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-87-plus-three-paired-FACs-20261127-fine-complement-balanced-coarse-companion-field-energy-L160-K160.npz>`;
:download:`complete raw/companion magnetic blocks <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-87-plus-three-paired-FACs-20261127-fine-complement-balanced-coarse-companion-raw-and-broad-field-refinement.npz>`;
:download:`signed voltage sensitivity for every drive <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-87-plus-three-paired-FACs-20261127-fine-complement-balanced-coarse-companion-FAC-block-voltage-sensitivity.npz>`.

:download:`Same fine-current fields, integrals through degree 160 <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-87-plus-three-paired-FACs-20261127-fine-complement-balanced-coarse-companion-poloidal-energy-L160.npz>`;
:download:`Raw and fine driving work and magnetic response <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-87-plus-three-paired-FACs-20261127-fine-complement-balanced-coarse-companion-response-work-and-amplitudes.npz>`;
:download:`Voltage changes by physical current source <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-87-plus-three-paired-FACs-20261127-fine-complement-balanced-coarse-companion-source-resolved-voltage-changes.npz>`;
:download:`Original-response holdout ring <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-90-driven-responses-independent-250km-ring.npz>`;
:download:`original and raw FAC responses together <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-87-plus-three-paired-FACs-20261127-fine-complement-93-coordinated-source-side-Faraday.npz>`;
:download:`balanced fine circuits <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-87-plus-three-paired-FACs-20261127-fine-complement-balanced-coarse-companion-90-balanced-Faraday.npz>`;
:download:`joint circuits <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-87-plus-three-paired-FACs-20261127-fine-complement-balanced-coarse-companion-93-joint-Faraday.npz>`;
:download:`independent joint solve and separate equation defects <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-87-plus-three-paired-FACs-20261127-fine-complement-balanced-coarse-companion-individual-equation-Schur-check.npz>`;
:download:`joint currents and Ampère checks <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-87-plus-three-paired-FACs-20261127-fine-complement-balanced-coarse-companion-93-joint-Ampere-on-solved-rates.npz>`.

:download:`Complete smooth work on both rates <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-87-driven-responses-complete-current-field-all.npz>`;
:download:`smooth projections of the independent ring <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-87-driven-responses-independent-250km-ring-smooth-control.npz>`;
:download:`signed coarse and fine voltage contributions <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-87-driven-responses-independent-250km-ring-smooth-control-by-space.npz>`;
:download:`78-pattern <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-78-free-eight-longitude-smooth-work-by-space.npz>`,
:download:`81-pattern <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-81-joint-eight-longitude-smooth-work-by-space.npz>` and
:download:`84-pattern <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-84-combined-responses-from-fixed-eight-longitude-smooth-work-by-space.npz>` smooth test histories;
:download:`local-contrast selection and prospective coverage <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-87-plus-three-paired-FACs-20261127-contrast-prospective.npz>`;
:download:`complete-work FAC patterns <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-87-plus-three-paired-FACs-20261127-fine-complement.npz>` and
:download:`their independently integrated coverage <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-87-plus-three-paired-FACs-20261127-fine-complement-prospective.npz>`.

On the nine-FAC branch the full family of 7,405 smooth FAC tests
also gives a useful caution. The norm of work on the coarse family
falls from 0.0591 to 0.0209, but the orthogonal fine part stays at
0.2001–0.2003 V per unit FAC density. The combined norm only falls
from **0.2087 to 0.2014**. Improved voltage on one loop is not
convergence on all closed currents.

The sibling 78-pattern solve instead releases three extra FACs.
On the same 7,405 tests, the fine part *does* improve, from 0.2001
to 0.1813, while the coarse part rises from 0.0591 to 0.6089.
The combined norm grows from **0.2087 to 0.6353** on the fixed
drive; over all mixtures of the three imposed drives the growth
factor ranges from 2.60 to 3.38. The failure of this refinement is
primarily in the original currents' response, even though the
new source shapes reduce work on their own finer family.
On those same free rates the entire smooth family projects the
100 km and 500 km footprints to −402.99 and −103.69 mV, versus
−418.75 and −105.27 mV on the independent geographic circuits.
:download:`All 7,405 smooth tests after releasing the three FACs <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-78-free-complete-current-field-all.npz>`;
:download:`their footprint projections <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-78-free-complete-current-field-footprints.npz>`.

:download:`Retargeted free and held rates <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-81-joint.npz>`;
:download:`geographic circuits on those exact rates <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-81-joint-Faraday-L208-T384.npz>`;
:download:`independent Ampère patches <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-81-joint-matched-Ampere.npz>`;
:download:`five poloidal degrees crossed with three current spaces <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-81-joint-poloidal-degrees.npz>`;
:download:`circuits on all fifteen re-solves <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-81-joint-poloidal-degrees-Faraday.npz>`;
:download:`parent-increment reconstruction control <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-81-joint-parent-increments-Faraday.npz>`;
:download:`all 7,405 FAC tests on the nine-FAC branch <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-nine-FAC-K96-78-driven-20261127-complete-current-field-all.npz>`.

:download:`Induced-current geographic circuits <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-nine-FAC-K96-78-driven-20261127-Faraday.npz>`;
:download:`extra-FAC solve by reciprocal source work <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-78-source-side.npz>`;
:download:`extra-FAC geographic circuits <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-78-source-side-Faraday-L208.npz>`;
:download:`higher-cutoff circuits after assembly from individual equations <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-78-free-Faraday-L208-T384.npz>`;
:download:`individual current equations on those same rates <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-78-free-current-equations.npz>`;
:download:`diagnostic by physical load <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-78-free-geographic-current-balance.npz>`;
:download:`enclosed-current observations on those rates <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-78-source-side-Ampere.npz>`;
:download:`direct FAC source-quadrature comparison <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-75-free-plus-three-paired-FACs-20261127-poloidal-source-quadrature-change.npz>`.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/bisected-apex-K96-48-free-six-plus-three-closed-FACs-20261127-51-free-balanced-63-free-Faraday-drives.png
   :alt: Both circuits improve after the response re-solve, but the maximum over unit drives stays well above zero; one drive nearly cancels at 100 km.

   Free solves from left to right: 48, 51 and 63 patterns. The
   logarithmic axis shows absolute error; the signed values appear
   in the table. No conditional or fixed-FAC state is plotted.

:download:`63-pattern free and conditional rates <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-K96-48-free-six-plus-three-closed-FACs-20261127-51-free-balanced-63.npz>`;
:download:`geographic circuit observations <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-K96-48-free-six-plus-three-closed-FACs-20261127-51-free-balanced-63-Faraday.npz>`;
:download:`Ampère on the same currents <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-K96-48-free-six-plus-three-closed-FACs-20261127-51-free-balanced-63-matched-Ampere.npz>`;
:download:`measured versus predicted response work <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-K96-48-free-six-plus-three-closed-FACs-20261127-51-free-balanced-63-poloidal-toroidal-prediction-check-20261127.npz>`.
:download:`All original and nine FAC work equations <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-K96-48-free-six-plus-three-closed-FACs-20261127-51-free-balanced-63-current-equations.npz>`;
:download:`load-by-load diagnostic attribution <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-K96-48-free-six-plus-three-closed-FACs-20261127-51-free-balanced-63-geographic-current-balance.npz>`;
:download:`3,864 wider closed test pairs <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-51-and-63-free-all-current-tests-20261127-balance.npz>`;
:download:`refined poloidal test integration <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-51-and-63-free-all-current-tests-20261127-balance-poloidal-q14-n512.npz>`;
:download:`independent energy of the change <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-51-and-63-free-all-current-tests-20261127-direct-increment-energy.npz>`.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/bisected-apex-K96-48-free-six-plus-three-closed-FACs-20261127-51-free-Faraday-and-Ampere.png
   :alt: Both Faraday observers show a nearly one-volt departure at 100 km when three FACs are released. At fixed new currents, refining the observed field improves Ampère.

   Left: re-solve the currents at unchanged magnetic resolution.
   Right: do not re-solve; change only the magnetic reconstruction
   used to enclose the same volume and sheet currents.

:download:`Independent re-solve from the physical current spectra <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-K96-48-free-six-plus-three-closed-FACs-20261127-51-free-source-side.npz>`;
:download:`geographic Faraday terms on those rates <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-K96-48-free-six-plus-three-closed-FACs-20261127-51-free-source-side-Faraday.npz>`;
:download:`finite-area Ampère on those rates <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-K96-48-free-six-plus-three-closed-FACs-20261127-51-free-source-side-matched-Ampere.npz>`;
:download:`independent voltage rows on all closed FAC contrasts <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-all-balanced-pairs-geographic-20261127-physical-rows.npz>`;
:download:`re-solve from individual current work <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-K96-48-free-six-plus-three-closed-FACs-20261127-51-free.npz>`;
:download:`each original current equation <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-K96-48-free-six-plus-three-closed-FACs-20261127-51-free-current-equations.npz>`;
:download:`signed load and frozen-adjoint comparison <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-K96-48-free-six-plus-three-closed-FACs-20261127-51-free-geographic-current-balance.npz>`.

**Can this prescribed gradient itself be incompatible at grazing?**
Write :math:`\beta=B_{0r}(R,\Omega)` on the upper sphere. For the
actual drive :math:`\Phi=\beta^2\psi`, its surface gradient is :math:`\beta g`,
where :math:`g=(2\psi\nabla_\Omega\beta+\beta\nabla_\Omega\psi)/R`.
Set :math:`h=(r-a)/(R-a)`. The explicitly constructed field

.. math::

   E_L=h(r)(\hat r\times g)\times B_0(r,\Omega)
      =h(r)\,[B_{0r}g-\hat r(B_{0t}\cdot g)]

is ideal throughout the gap. Its lower trace vanishes; its upper
tangential trace is exactly the prescribed gradient. The normal
component remains finite at the upper grazing curve, without division
by :math:`B_{0r}`. Surface Faraday gives zero normal magnetic-rate
increment at both ends. For an admissible magnetic test :math:`b`,
integration by parts pairs :math:`-\nabla\times E_L` with :math:`b` through
the prescribed boundary work only: :math:`E_L\cdot\nabla\times b=0`
also on a field-aligned separating sheet. Cauchy--Schwarz therefore
gives an upper bound :math:`\|\dot b\|^2\leq\|\nabla\times E_L\|^2`
in the nondimensional magnetic norm of this zero-normal switch.
The lift need not have a force-free magnetic rate and does **not** give
the magnetic solution or certify any individual circuit.

For all three actual drives, independent Cartesian voltage differences
recover the upper tangential trace to :math:`1.1\times10^{-9}` relative.
The spectral curl agrees with Cartesian differences at relative
errors :math:`7.00\times10^{-6},\,4.37\times10^{-7},\,2.73\times10^{-8}`
when the difference interval is quartered twice. Doubling the radial
energy quadrature from 8 to 16 changes the curl Gram by
:math:`8.1\times10^{-11}` relative. The 39- and 48-pattern magnetic
energies both span 8.84--10.22% of the lift energy over the whole
drive space. This rules out an obligatory singularity of *this input*;
it is deliberately not a tight energy-error estimate.

:download:`Independent smooth-lift fields, curl and energy <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-ideal-upper-gradient-lifting-20261126.npz>`.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/bisected-apex-shared-six-FAC-joint-source-field-comparison-20261126.png
   :alt: At four toroidal measurement degrees, adding the FACs changes the 100 km voltage far more than doubling the field intervals. On fixed rates a finer magnetic field substantially improves Ampère.

   Left: each line is a re-solve, measured with the same independent
   operator. Right: one re-solve, measured on the same physical current
   patches using three field representations. These are different tests.

:download:`Crossed comparison, signed terms and replay checks <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-shared-six-FAC-joint-source-field-comparison-20261126.npz>`;
:download:`all physical current equations on the finer field <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-shared-six-FAC-K96-m140-switch-20261126-current-equations.npz>`.

Interpret the comparisons in this order:

* Compare frozen and re-solved rates at fixed field, and 27 versus 30
  patterns at each field. Test the individual current equations as well
  as their projections. A projected equation residual or a work identity
  at machine precision cannot establish a physical voltage balance.
* Compare the two fields at fixed current space using exactly the same
  signed circuit rows. Check the result on both held-out sizes and under
  the independent observation cutoffs. A sign change caused by the
  observer is not evidence of convergence of the evolution.
* Do not transfer the earlier finite-equilibrium bounds to a different
  field or a new source space. If a suspected nonzero voltage is smaller
  than the remaining current or observation uncertainty, the test is
  inconclusive there. Only a resolved switch justifies proceeding to
  both boundaries, interface currents, ribbon rates and full energy on
  a single evolving trajectory.

:download:`Common-field work and switch solve <../validation/igrf_interface_transmission_2026-10-24/shared_switch_work.py>`;
:download:`independent circuit observer <../validation/igrf_interface_transmission_2026-10-24/apex_perimeter_check.py>`;
:download:`Ampère contours <../validation/igrf_interface_transmission_2026-10-24/grazing_current_contours.py>`.

.. _igrf-adjacent-apex-pairs:

Local FAC pairs: separate current placement from field resolution
-----------------------------------------------------------------

Let :math:`u` be traced apex radius and :math:`v` periodic apex longitude.
On each of the existing 12 apex intervals use a compact, unit-integral
lobe :math:`U_i(u)`; use 32 equally spaced, overlapping unit-integral
longitude lobes :math:`G_j(v)`. Each lobe is proportional to
:math:`(1-x^2)^3` on its support and zero elsewhere. For every adjacent
pair of apex intervals a new physical current carries

.. math::

   f_{ij}=(U_i-U_{i+1})G_j,\qquad
   I^u_{ij}(u,v)=G_j(v)\int_{u_I}^{u}(U_i-U_{i+1})\,du'.

Thus each FAC has one unit of outgoing and one of returning current;
the associated sheet transport vanishes at both outer edges of its
support. The gap currents follow the two *traced IGRF legs*. These
additional currents do not cross the upper sphere: by integration by
parts the imposed gradient electric increment does no work on them.
Their magnetic fields at the upper sphere are **not** set to zero.
Retain all old currents, separating sheets and signed mutual work.
No held-out circuit selects the source sites or enters the re-solve.

Cross five nested-or-paired current choices (0, 96, 176, 192 and 352
extra currents) with poloidal field degrees 48, 60, 72, 84 and 96.
Use all 81 normalized upper drives. Independently measure the signed
geographic flux through the same finite loops at degrees 144, 176 and
208. At solved degree 96 and observed degree 208:

.. list-table:: Maximum defect over the physical drives, volts
   :header-rows: 1

   * - Circuit
     - Parent
     - All 352 pairs
   * - 100 km, original (2 / 3)
     - 0.605 / 1.178
     - 0.449 / 1.784
   * - 100 km, independently located (12 / 13)
     - 0.173 / 0.369
     - 0.356 / 0.546
   * - 250 km, independently located (10 / 11)
     - 0.027 / 0.355
     - 0.033 / 0.955
   * - 500 km, three remote controls (7 / 8 / 9)
     - 0.0056 / 0.0165 / 0.0072
     - 0.0240 / 0.0159 / 0.0168

The exact incremental voltage on every listed loop is zero. All five
upper-connected groups remain below 0.697% of their applied-voltage
scale across the 25 re-solves. At the finest solve their range is
0.102--0.579%. The lower values in volts have no nonzero applied loop
voltage to use as a relative denominator.

Two effects are visible separately:

* **Current representation.** The magnetic energy outside the trial
  falls from 6.56 to 6.04% for circuit 2 and from 8.28 to 7.62% for
  circuit 3. Yet on circuit 3 the native work also grows (1.180 to
  1.755 V). Energy projection improves; its spurious upper drive
  need not decrease monotonically. Using the same 11 apex pairs but
  alternating the two sets of 16 meridians gives 0.388 and 1.525 V
  independently on that circuit. Both sets use the **same patch
  widths**. They test placement on the half-grid, not a rotation of
  the full 32-meridian grid. Eliminating the inherited currents for
  this test reproduces the corresponding full and even-grid direct
  solves to within 0.0032 and 0.0054 V on every circuit.
* **Field representation.** For circuit 0 the current is already in
  the trial; its native total is below 10 nV on the full solve. The
  geographic reconstruction nevertheless gives 0.238 V. On circuit 3
  the last solved-field step (84 to 96) changes the signed response by
  0.0082 V, while the last observation step (176 to 208) changes it by
  0.198 V; on circuit 13 the observation step is 0.611 V. These are
  changes of operators, not differences of their norms. Neither is a
  bound on all omitted orders.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/adjacent-apex-placement-and-field-20261125.png
   :alt: Two equal-sized placements give different 100 km ribbon defects. Increasing the solved field degree at fixed current space leaves one near 1.8 V.

   The two middle choices at left have the same number of FACs and
   are not nested. At right the current trial and geographic
   observation are fixed; only the poloidal solve degree changes.

**Independent controls.** Refining the physical poloidal source from
20/16 to 28/24 quadrature nodes per turning-angle/longitude panel and
actually re-solving changes no signed degree-208 voltage by more than
:math:`3.7\times10^{-9}` V. Refining the physical observation of the
added sources from 20/18 to 26/24 changes none of the four 100 km
voltages by more than 2.9 microvolts on the fixed rate. On the parent
rate, splitting toroidal radial integration at the *observer's* exact
edges changed circuits 2 and 3 by only 0.083 and 0.085 mV.
None of these checks varies the solved toroidal field space.

On the same 81 switch rates, integrate the solved magnetic scalar
against independent geographic harmonics through degree 8 and compare
its radial curl with the flux of **all** physical FAC and separating
sheet sources. On spheres of radius 1.08, 1.30 and 1.49 reference
radii the band-limited relative operator differences are below
:math:`2.3\times10^{-9}` for both shell rules and both states.
This is a resolved volume Ampère test, not a pointwise sheet test.
The separate lower-area FAC versus Cartesian edge-outflow error is
below :math:`7.5\times10^{-15}` for the periodic-plus-patch family.
That continuity identity checks its prescribed return; it does not
independently measure the full sheet current from the magnetic jump.

**Does the instantaneous drive itself blow up?** At fixed magnetic
field resolution let :math:`H\dot x=-e` denote the 81 switch solves.
The drive-to-rate energy Gram is :math:`-e^T\dot x`. For a nested
trial the added rate is energy-orthogonal to the parent trial, so the
difference of energy Grams can also be computed directly from the
added currents and their Schur complement. The two evaluations agree
to within :math:`4.3\times10^{-7}` of the largest total squared norm.
Across this enrichment the measured maximum rate norm changes by
less than one part per million; the largest *added* rate norm is
1.745% of the largest total rate norm. On the physical drive that
most changes circuit 3, the added field is 1.95% of the total norm
on that same drive. Its work with a local test can still change by
volts. This sequence shows no global energy blow-up; it is not a
continuum bound on the impulsive drive and it is **not** an energy
balance for an evolving steady-state history. See
``adjacent-apex-drive-energy-20261125``.

:download:`Signed same-rate boundary, current and convergence checks <../validation/igrf_interface_transmission_2026-10-24/adjacent-apex-independent-switch-20261125.npz>`;
:download:`independent volume Ampère check <../validation/igrf_interface_transmission_2026-10-24/adjacent-apex-total-ampere-20261125.npz>`.
Each companion JSON records the geometry and input hashes. Generate
the patch loads with ``apex_patch_work.py``, assemble and re-solve
with ``apex_patch_solve.py``, and observe with
``apex_patch_observation.py`` (closed and upper groups, then
``compare`` and ``ampere``). The angular placement control uses the
same stored work, not a new field or a tuned boundary condition.

What if the grid cannot exchange current between longitude columns?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The 352 adjacent-height pairs have zero height-integrated FAC in
each of the 32 columns. A general balanced grid of 384 lobes has
383 independent differences. Use just 31 more currents,
:math:`U_6(G_j-G_{j+1})`, at the middle apex cell (1.2601--1.3201
reference radii). The primitive in longitude gives their local
ionospheric return. For any balanced lobe charges, move each
column's deviations by height pairs and its total by these longitude
pairs. This constructs every balanced pattern on **this grid**;
it says nothing about all continuum currents. Other tree choices
can change a divergence-free return-sheet circulation. Here we
test only the switch with zero lower normal-rate increment.

At each of five poloidal degrees, re-solve with 0, 352, 368 and
383 new currents (3,593 total on the complete grid). Preserve the
upper drive, separating sheets, lower law and signed mutual work.
The two previously available finest solutions reproduce their
independent voltage operators to within 0.2 microvolts absolute
plus relative roundoff. Source placement was independent of the
thirteen closed circuits. Restricting the *imposed seed* to degree
2, 3, 5 or 8, and normalizing in the corresponding physical drive
metric, gives 0.423, 0.539, 1.017 and 1.928 V on circuit 3.
High driving degrees amplify the effect but are not required for it.

The absence of charge exchange from the **352-pair family** did
not mean it was absent from the **whole solve**. Let :math:`K`
be magnetic energy on the new transfers and :math:`S` their energy
after subtracting the best representation in the previous trial.
The extreme eigenvalues of :math:`Sx=\lambda Kx` are
:math:`3.66\times10^{-5}` and :math:`9.74\times10^{-4}`: at least
99.90% of the energy of *every* combination was already represented.
The new drive-to-rate increment has 0.544% of the maximum total
rate norm. Computing its squared norm from the full field Gram
and from the change in boundary work agrees to 0.012% of the
increment Gram norm. This is a magnetic **rate** identity, not
an energy balance over time.

On circuit 3 the last solved-field (84 to 96) and observer (176 to
208) changes are 0.009 and 0.196 V in operator norm. Reversing the
linear-system ordering changes no physical circuit by more than
4 microvolts. Neither that arithmetic nor the final observer step
accounts for the 1.886 V *native* contribution on the same worst
drive. Another location (circuit 13) still changes by 0.612 V
under observer refinement. The four 500 km circuits (5, 7, 8, 9)
give 0.014, 0.021, 0.013 and 0.017 V; that alone does not bound
errors at 250 km or establish convergence at all 500 km locations.
Each of the five prespecified groups of eight upper circuits remains
below its 1% group criterion. The new sheet returns balance their physical
FAC across a cut through the populated cell on both IGRF legs to
better than :math:`6\times10^{-16}` relative.
Independently, integrating the radial curl of the magnetic rate
against geographic harmonics through degree 8 on spheres at 1.08,
1.30 and 1.49 reference radii agrees with the flux of all transported
FAC and separating sheets to within :math:`2.3\times10^{-9}` relative
on the complete switch. This does not check arbitrarily narrow FACs
or replace the failing Faraday tests.

**Where do the field differences enter?** On the 352-pair solve,
evaluate the independent poloidal Green field first at the *same*
degree (96) as the native radial field, then through 208. On each
circuit's own worst geographic drive, four signed contributions
add to the physical voltage. Values are volts:

.. list-table::
   :header-rows: 1

   * - Circuit
     - Native work
     - Green minus native P, through 96
     - Green P above 96
     - Geographic minus native T
     - Total
   * - 0 (represented)
     - 0.000
     - +0.008
     - +0.133
     - +0.097
     - 0.238
   * - 2 (held out)
     - +0.382
     - +0.001
     - −0.001
     - +0.067
     - 0.449
   * - 3 (held out)
     - +1.750
     - +0.054
     - +0.026
     - −0.047
     - 1.784

P and T denote poloidal and toroidal magnetic fields. The same-band P
comparison includes radial discretization and integration, not just
radial spline truncation. Re-observing P through degree 144 with the
separate integration changes none of these three signed operators
by more than 0.0037 V. This comparison uses the 352-pair rates,
not the subsequently completed grid. See
:download:`signed physical field budget <../validation/igrf_interface_transmission_2026-10-24/adjacent-apex-magnetic-field-budget-20261125.npz>`.

:download:`Independent complete-grid voltages and signed native work <../validation/igrf_interface_transmission_2026-10-24/complete-apex-independent-switch-20261125.npz>`;
:download:`total-current check on the complete grid <../validation/igrf_interface_transmission_2026-10-24/complete-apex-total-ampere-20261125.npz>`;
:download:`transfer-energy spectrum and smooth-driver controls <../validation/igrf_interface_transmission_2026-10-24/complete-apex-column-energy-20261125.npz>`.
Use ``--column-cell 6 --extend-part`` for the two work components
and ``--column-cell 6`` for their independent geographic observers;
then run the same switch solve, the observer's ``complete`` and
``ampere`` checks, and the solve driver's ``--column-energy`` check.

.. _igrf-closed-voltage-spectrum:

Which current orders actually carry the voltage?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The spectrum of the *test current* is not the spectrum of its
*voltage*. Fix the completed magnetic rate and, for each circuit,
fix the upper drive that maximizes its independently reconstructed
geographic voltage. Resolve the test FAC in periodic **apex
longitude**: the geographic longitude of the traced field line's
:math:`B_{0r}=0` apex, held fixed along the line. This is not
spherical-harmonic order on the evaluation sphere. For the four
longitude-separated pairs the two ends have the same height profile
:math:`U(u)`; only their angular factor changes. In particular the
longitude mean of their difference vanishes. Pair its analytic
sine and cosine moments directly with the reconstructed toroidal
shell scalar, and by Fourier synthesis on the curved IGRF legs with
the poloidal field. Test the transform independently with a single
known dipole order. No ribbon is fitted or added as a model equation.

The joined toroidal field contains exactly orders 0--64 in these
coordinates. On circuit 3 the native total on this drive is
**+1.886 V**; the contribution above order 64 is **−0.022 V** and
is necessarily poloidal. The signed contribution through order 64
is therefore **+1.909 V**, not a small remainder. This rules out
missing high longitude orders *of the test* as the dominant term on
this particular state and drive. It is not a bound on how refining
the trial longitude or magnetic field might change a **new** solution.

Within each retained nonzero order the existing periodic FAC trial
contains :math:`w` and the zero-integral cubics :math:`U_i-w`.
Project the radial lobe onto this space with its integral fixed at
one; the test current still carries unit flux at each end. The
voltage of this 12-cell projection must vanish at every retained
order in the native magnetic equations. Bisect each cell once and
twice and evaluate these projected tests on the **same** rate.
The new radial spaces contain the old one by exact knot insertion.
A nonzero voltage on the finer projected test identifies a missing
weak equation on this finite field; it is not the voltage of a
re-solved refined model.

The check against the equations already enforced succeeds: the largest
absolute partial sum for the 12-cell tests, across all four circuits
and all orders through 64, is **0.057 µV**. The table gives signed
voltages on the same four rate/drive pairs. The first four columns
after the circuit ID include only apex orders through 64; the last two
include the whole footprint. The two magnetic field evaluations use
the same current rates.

.. list-table:: Resolved-scale closed voltages [V]; the switch requires zero.
   :header-rows: 1

   * - Circuit
     - 12 cells
     - 24 cells
     - 48 cells
     - Actual lobe, through 64
     - Full native work
     - Independent geographic field
   * - 0 (in the trial)
     - 0.000
     - −0.029
     - −0.031
     - −0.031
     - 0.000
     - 0.231
   * - 2
     - 0.000
     - +0.478
     - +0.473
     - +0.472
     - +0.511
     - +0.572
   * - 3
     - 0.000
     - +1.876
     - +1.909
     - +1.909
     - +1.886
     - +1.928
   * - 11
     - 0.000
     - +0.767
     - +0.769
     - +0.769
     - +0.777
     - +0.975

For circuit 3, the actual lobe gives −0.487 V through order 16,
+0.959 V through 24 and +1.807 V through 32. Both the sign
and the cancellation matter: merely counting angular degrees of
freedom or inspecting the FAC power spectrum would miss them.
Summing the reconstructed poloidal and toroidal contributions
reproduces native work on each drive within 0.026 µV. Refining the
poloidal sampling changes any cumulative projected voltage by at
most 0.0026 µV. These are replay and quadrature checks, **not**
error bars on the independently evaluated geographic field.

Thus a specific missing family of equations is visible on the
completed solution: closed test currents with **finer variation in
field-line apex height at already represented longitude orders**.
One bisection of the existing radial cells exposes nearly the whole
within-band defect on the three held-out drives. This neither
explains the separate geographic field error on the represented
control nor proves that enriching the solve will remove the defect.
The next discriminating re-solve is to admit these nested radial
redistributions for both sine and cosine phases without fitting the
footprints. Retain both boundaries and the sheet returns. Compare
all old and withheld circuits on the new rates with the same
independent magnetic observers before proceeding to a time history.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/complete-apex-voltage-scales-20261125.png
   :alt: Independent and native voltages, and signed work under nested test-footprint projections.

   Left: how much voltage comes from the solved field before switching
   to the independent geographic reconstruction. Right: the physical
   footprint is kept fixed and its apex-height profile is represented
   at three resolutions. In both panels **the solution is unchanged**.

:download:`Signed contributions by order, fixed drives and quadrature controls <../validation/igrf_interface_transmission_2026-10-24/complete-apex-voltage-diagnosis-20261125.npz>`;
:download:`source, input hashes and signed summary <../validation/igrf_interface_transmission_2026-10-24/complete-apex-voltage-diagnosis-20261125.json>`.
Reproduce with ``closed_voltage_spectrum.py`` for ``poloidal`` and
``toroidal`` using ``--apex-subdivisions 1 2 4``. Toroidal shells
can be partitioned with ``--shell-part INDEX COUNT``; supply every
part to ``compare --parent``. The comparison checks the shell
partition, drive, endpoints and geometry before summing.
An independent, unpartitioned replay applied the original shell
sources in their saved column order. Its cumulative signed voltages
and the three projected voltages differ from the batched shell
assembly by at most **0.0011 µV**. See the
:download:`serial spectrum replay <../validation/igrf_interface_transmission_2026-10-24/complete-apex-voltage-serial-replay-20261125.npz>`.

**Source check for the proposed re-solve.** The 24-cell trial uses
the same knots as the 24-cell test above. Knot insertion maps all
nine coarse radial redistributions into the 21 fine ones, preserving
both their FAC densities and their sheet primitives. There are 12 new
independent radial directions per retained real angular phase, not
an independent unknown on every traced line. As a first physical
integration check, evaluate the radial and tangential divergence-free
current harmonics through geographic degree 96 on spheres at
1.0802, 1.2601 and 1.4400 reference radii. For seven currents sampling
the mean, sine and cosine and both ends of the new grid, crossing two
meridional quadratures (14 and 22) with two longitude counts (288
and 384) differs from (30, 448) by less than
:math:`7\times10^{-13}` in relative angular norm. This is a check
of sampled volume sources. It does not establish convergence in
shell radius, the magnetic cross terms, or the re-solved voltage.
Reproduce with ``periodic_current_work.py check-source`` and
``--apex-subdivisions 2``;
:download:`fine-grid current coefficients and quadrature comparisons <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-source-quadrature-20261125.npz>`.

.. _igrf-bisected-height-solve:

Bisecting the apex heights in the magnetic solve
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Retain all 3,593 currents of the completed trial. Let :math:`P` be
the exact knot-insertion matrix taking the nine coarse cubic
densities to their representation in the 21 fine cubics. Select
twelve fine unit columns that complete the span of :math:`P`
(pivoted QR depends only on the knots). Subtract one overlapping
coarse lobe from each. This makes each added FAC locally balanced:

.. math::

   \rho_{jm}(u,v)=(U^f_j(u)-U^c_{k(j)}(u))F_m(v),\qquad
   I^u_{jm}(u,v)=F_m(v)\int_I^u (U^f_j-U^c_{k(j)})\,du'.

Here :math:`F_m` is the real mean, a cosine or a sine. Its amplitude
is one independent current coordinate; the integral is its sheet
return, not a second amplitude. Subtracting the coarse lobe changes
neither the enlarged space nor its physical boundary conditions.
No observer location or measured voltage enters these definitions.

Pair new sources with **every** inherited current and with one
another. For the poloidal field, integrate the traced line tangent
against geographic harmonics, load the original radial Dirichlet
trial, and solve before pairing. Split the new source's radial
integration at the additional cubic knots (276 radii); the magnetic
trial functions and the inherited source loads stay unchanged. For
the toroidal field, solve on the same 191 physical spheres as the
parent; integrate through the finer apex knots on each sphere.
This first comparison therefore separates the new trial from a
change in the *parent* model. It does not establish convergence in
radial magnetic-work integration for all inherited currents.

Before solving, test actual stored work on two shells. At
:math:`r=1.34984`, synthesize four independent geographic vector
tests spanning degrees 1--16, 17--48, 49--72 and 73--96 on the two
curved legs. Their work with all 1,548 added FACs agrees with the
forward source packet within :math:`1.1\times10^{-13}` in the worst
row norm. Integrating all the old periodic sources on the fine knots
instead changes these four rows by at most
:math:`3.5\times10^{-13}` relative. At :math:`r=1.28573`, compare
the new toroidal energy against inner products of square-root
Poisson fields, doubling the meridional source quadrature. The
self-work error is :math:`8.4\times10^{-16}` relative. For four
independent groups of old currents (the original 83, the remaining
parent trial, meridional patches and longitude transfers), the
mutual-work discrepancies are below :math:`1.7\times10^{-15}`
in units of the respective product of field norms. These are
shell checks, not evidence about the time-dependent magnetic energy.
See the :download:`independent shell work, fields and provenance <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-independent-work-check-20261125.json>`.

Why add the fields before squaring them?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The first 24-cell assembly failed its energy test before producing
a voltage. At solved degrees 48 and 96, adding the new height
directions through order 16 gave three negative eigenvalues in
the computed normalized Schur complement. Fifteen older FACs describe three
broad, regular profiles of field-aligned current per unit magnetic
flux, each in five real longitude phases. Analytic closed currents
can reproduce most of their field. On one negative direction the
individual energy-normalized coefficients exceeded a million.
The radial quadrature of the poloidal **field metric** itself
agrees with an independent rule to :math:`4.1\times10^{-8}`
relative throughout its radial trial through degree 96.

Keep exactly the same physical current and compare the stored
quadratic form to the norm of its summed magnetic field. For the
degree-96 witness, ordinary evaluation of the old poloidal terms
gives :math:`-0.00230`. Summing the radial magnetic loads first
and then squaring gives :math:`+0.000110665` in the same units.
These are normalized magnetic work values, not energies in joules.
The new-current self term and its mutual term with the parent agree;
the loss is in evaluating the inherited, cancelling combination.
A failed Cholesky factorization is not evidence against Faraday's law.
Compensated products and sums distinguish two failures. At degree
48 the stored total on the witness is still negative
(:math:`-0.0001145`). At degree 96 its compensated total is
positive, but the stored poloidal part is :math:`-0.0021541`.
Only the toroidal part offsets it. Neither a sign from an
ill-conditioned Schur complement nor a positive total is sufficient
to certify the two field components.

To retain these FACs, subtract their magnetic projections onto
the parent analytic closed currents and rotate the resulting
15 differences. **Keep all 15.** Compute their self-energy from
the square-root magnetic fields and pair them with every other
current, including the separating sheets. This invertible change of
coordinates uses no external drive, circuit voltage, singular-value
cutoff or eigenvalue shift. It can also be used on the 12-cell parent
alone, separating the assembly change from adding more currents.
On the two negative directions, the rebuilt poloidal form reproduces
the directly integrated field energy to :math:`2.5\times10^{-7}`
relative or better. This tests magnetic work; the acceptance test
remains the independent finite-circuit voltage after re-solving.
See the :download:`signed current witnesses <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-energy-witnesses-20261125.npz>`
and :download:`direct poloidal field energies <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-energy-witness-P-20261125.npz>`.

**Separate radial control on the earlier 3,593-current rate.**
Hold the four drives from circuits 0, 2, 3 and 11 fixed. On 278
radii instead of 191, reconstruct the complete toroidal field,
its work on the current trial, and the 13 native circuit voltages.
No voltage on these four rates changes by more than 0.61 mV at
fixed rate. The toroidal energy Gram on their span changes by at
most :math:`1.3\times10^{-5}` relative. To estimate the feedback
on the rates, solve :math:`H\,\delta x=-\delta T\,x` with the
original metric and apply the independent geographic observer.
On each drive's own circuit the estimated changes are +0.0124,
+0.00595, −0.0172 and +0.0174 V, respectively. These are
first-order sensitivities, **not** voltages from a new solve or
an error bound on every drive. In particular, the original
1.928 V defect on circuit 3 is much larger than either radial
effect on its maximizing drive. See the :download:`fine-shell
actions and signed sensitivities <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-parent-radial-control-20261125.npz>`.

.. _igrf-bisected-switch-result:

The re-solved switch
~~~~~~~~~~~~~~~~~~~~

On both problematic currents the independently squared full fields
are positive (0.00019974 and 0.00053752). The repaired poloidal and
toroidal energies reproduce their respective field integrals within
:math:`1.3\times10^{-5}` relative. All twenty combinations of
current and poloidal-field resolution then factor without dropping
a current or shifting an eigenvalue. The smallest diagonal of the
equilibrated Cholesky factors is 0.000948. These are magnetic-rate
and assembly controls, **not** a time-integrated energy balance.
See the :download:`independent component energies and signed work
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-energy-reassembly-20261125.npz>`.

Use the same independent geographic degree-208 flux measurement on
the earlier 12-cell rate, the corrected 12-cell rate, and every
corrected 24-cell re-solve. The two 12-cell cases separate the change
in energy assembly from admitting new current equations. The order
labels refer **only to the newly added height profiles**; all parent
currents through longitude order 64 remain in every solve.

.. list-table:: Largest absolute voltage [V] over the same 81-dimensional upper drive family
   :header-rows: 1

   * - Circuit
     - Earlier 12
     - Corrected 12
     - Add through 16
     - Through 32
     - Through 64
   * - 2 · 100 km
     - 0.572
     - 0.580
     - 0.350
     - 0.215
     - 0.188
   * - 3 · 100 km
     - 1.928
     - 1.920
     - 0.581
     - 0.357
     - 0.138
   * - 11 · 250 km
     - 0.975
     - 0.987
     - 0.221
     - 0.333
     - 0.117
   * - 7 · 500 km
     - 0.021
     - 0.021
     - 0.032
     - 0.095
     - 0.108
   * - 0 · 250 km, represented control
     - 0.231
     - 0.231
     - 0.069
     - 0.075
     - 0.056

The worse wide result is not a missing upper drive on its test
current. On its physical maximizing drive the signed terms are
−0.00234 V (native work), +0.11224 V (geographic minus native
poloidal field) and −0.00147 V (geographic minus native toroidal
field). On circuit 3 they are instead +0.04870, +0.00344 and
+0.08624 V. Compare measurements of the **same** field component;
the poloidal and toroidal voltages need not vanish separately. For
example, on circuit 7 the physical reconstruction gives **+3.074 V**
and **−2.965 V** respectively on that same drive. The **+0.108 V**
net is the defect; neither of the approximately 3 V terms is an error.
Caution also applies to apparently small absolute lower defects.
On circuit 13 the signed response changes by up to 0.592 V between
geographic observation degrees 176 and 208, compared with a 0.239 V
final defect. This last step is not a tail bound. The five upper groups
remain below 0.709% on all 20 re-solves, but the closed-circuit and
time-history gates remain open scientific questions, not passed tests.
Download the :download:`complete original-circuit observations
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-original-independent-switch-20261125.npz>`
and the :download:`signed component comparison on identical drives
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-signed-field-budget-20261125.npz>`.

Independent location reserved before the solve
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

At the previously unused apex longitude and height, observers measure
the **entire** physical current on the same radial and perimeter rules.
This includes the 12-cell parent; its voltage is not borrowed from an
older observation. The last column compares signed operators; it is
not the difference between the two positive voltage maxima.

.. csv-table:: Held-out voltage at the new location [V], same 81 normalized drives
   :header: "Footprint and separation", "12 cells", "24 cells", "Observer step 176 to 208"

   100 km · apex height,0.3581,0.0911,0.2645
   100 km · longitude,0.5343,0.0567,0.0394
   250 km · apex height,0.1087,0.0489,0.0154
   250 km · longitude,0.3133,0.0206,0.00329
   500 km · apex height,0.00291,0.0248,0.00173
   500 km · longitude,0.0284,0.0276,0.000424

The narrow-circuit improvement transfers to an unfitted location;
the wide height-separated circuit instead worsens. The last
observation change is not a bound on the physical voltage error.
Across the prescribed 100, 250 and 500 km footprints,
the traced centre separations at the two ends of the field line are
604.8 / 547.3 km (apex-height separation) and 600.0 / 611.0 km
(longitude separation). Testing the chart tangent against the 2020
IGRF field on 840 samples gives a maximum sine misalignment of
:math:`1.42\times10^{-7}`; the along-line variation of the sampled
background flux per unit label area is below :math:`2.46\times10^{-7}`.
These are sampled geometry checks, not substitute voltage checks.

The wide probes are not two almost identical currents. Integrating
the absolute difference of their two unit-integral cubic footprints
gives 89.6% and 89.7% of the disjoint-pair value for the two
500 km orientations. The 100 and 250 km lobes are disjoint.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/bisected-apex-held-out-circuits-20261125.png
   :alt: Re-solving with 24 apex cells reduces every 100 km voltage but not every 250 or 500 km voltage.

   Thirteen distinct original circuits and six at the reserved
   location (IDs 6 and 7 refer to the same physical pair).
   The field-first energy compares otherwise identical 12- and
   24-cell trials. The original measurements reuse older source
   integrations; the six new ones remeasure every current on
   the same rule. Neither is extrapolated to exact resolution.
   :download:`Full signed responses, all 19 lower circuits and
   40 upper circuits on the same 20 re-solves
   <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-complete-independent-switch-20261125.npz>`.

Localizing the remaining voltage
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The archived geographic measurements use the same angular cutoff,
but some older current
columns through degree 144 used a different radial or perimeter
quadrature. They are not a single common integration rule on all
5,141 currents. On circuit 11, the geographic-minus-native voltage
splits into −0.421 V from the 15 current differences, +4.519 V from
the remaining parent currents and −4.084 V from the added currents.
Their sum is only +0.015 V. This partition depends on the chosen
current coordinates; the total does not. Recombining the stored
voltages through component or current differences instead of the
original source coordinates moves their signed operators by less
than 0.26 µV. Thus loss in that last summation is far too small;
inconsistent integration of terms before summation is a distinct
possibility. See the :download:`same-drive current partition
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-signed-current-budget-20261125.npz>`.

Forcing scale is not the sole explanation either. Restrict the
response and its physical RMS drive Gram to
:math:`\Phi=B_{0r}^{2}Y_{\ell m}` with seed degrees through
2, 4, 6 or 8. The respective bounds computed for circuit 7 are
0.0209, 0.0425, 0.0717 and 0.1084 V, on the same 24-cell rate
operator. The seed degree is not the bandlimit of the complete
electric field, and these subspaces do not replace the acceptance
test over the full drive family.

The last joint refinement is also available without changing drives.
Advance added current order 32 to 64, solved poloidal degree 84 to 96,
and geographic observer degree 176 to 208. The largest change of the
signed operator on circuit 7 is 0.0162 V (individual changes 0.0163,
0.00028 and 0.00044 V). On circuit 3 it is 0.280 V (0.268, 0.00238
and 0.171 V individually). These are differences, not tail bounds.
One wide result is relatively insensitive to both degree increments
while still failing; the narrow result is not. On the represented
control the mixed current / solved-field difference alone is 0.116 V.
Refining one axis cannot certify the others.

Match the angular degrees *before* attributing the wide residual to
missing harmonics. On the physical maximizing drive for circuit 7,
the radial Green integral through degree 96 exceeds the solved
degree-96 poloidal work by **0.05295 V**. The archived degree-208
poloidal integral contributes another **0.05930 V** relative to that
Green measurement. The first difference cannot be due to omitted
angular degrees above 96. The second still combines the angular
tail and the different source/perimeter rules of some older
observations. Circuit 0 gives +0.00196 and +0.05447 V for the same
two comparisons; circuit 3 gives +0.01004 and −0.00660 V.
Download the :download:`matched-degree field comparison
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-same-degree-poloidal-20261125.npz>`.

Reintegrating **every** current for those same three circuits resolves
the apparent angular tail on the wide circuit. At geographic degree
208, replacing the archived poloidal observer with the common one
changes circuit 7 by **−0.059277 V** on its original maximizing drive.
With this common observer, increasing degree 96 to 208 gives
**+0.000020 V** on that drive, and at most **0.000098 V** over the
whole drive family. The earlier apparent +0.05930 V tail was almost
entirely a difference in measurement, not missing harmonics. The
common degree-208 poloidal flux still exceeds the native degree-96
work by **0.05297 V** at 96 radial source samples. Within the older
measurement, the change comes from degrees 1--144, not the two
higher bands. In the original current coordinates, −0.05912 V
of −0.05928 V comes from the older periodic closed-current columns.
On circuits 0 and 3 the common degree-208
observer changes the archived poloidal measurement by −0.05012 and
+0.01672 V respectively. These comparisons hold the physical rate
and the maximizing drive fixed; they do not substitute an older
toroidal observation for a new measurement of the full loop.
Download the :download:`common geographic poloidal work for every
current and angular band <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-common-poloidal-0_3_7-20261125.npz>`.

Remeasuring **both** components on the common rule now gives the
following whole-loop comparison. Each maximum is taken afresh
over all 81 drives, without moving the circuit or changing its
24-cell magnetic solution. The last two columns are *signed*
parts of the common total on its maximizing drive, not separate
maxima:

.. csv-table:: Degree-208 closed-circuit defect [mV]
   :header: "Circuit", "Archived total", "Common total", "Solved work", "Field measurement minus solved work"

   0 · 250 km (represented),56.18,12.87,0.00,12.87
   3 · 100 km,138.38,157.04,62.86,94.19
   7 · 500 km,108.44,58.85,−2.30,61.15

The toroidal remeasurement alone changes circuit 7 by +0.93 mV
on the old maximizing drive, versus −59.28 mV poloidal. These
common totals still use the 96-point global poloidal source
interpolant. They do not incorporate the finer source control
below. Download the :download:`common total voltage and signed
work on the new worst drives
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-common-switch-0_3_7-20261125.npz>`.

The change in the solve can also be measured without either
geographic observer. Maximize the absolute native work itself
over the 81 drives. On circuit 3 it falls from 1.883 V on the
12-cell trial to 0.591, 0.328 and 0.0968 V as the added 24-cell
directions reach longitude orders 16, 32 and 64. Circuit 7
falls from 0.01795 to 0.00264 V despite its worse independently
measured total. Trial refinement therefore improved the solved
work on both circuits, but did not make the independent field
measurements equally accurate.

Which field is being tested?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

There are three distinct measurements. A *degree-matched* work
uses the poloidal and toroidal fields of the actual solve. A
*fixed-degree* work applies the degree-96 poloidal field map to the
same current rates, even if those rates were solved at degree 48.
The independent geographic measurement instead reconstructs the field
from its physical currents and integrates the traced circuit. Only
the first must vanish, to solver and quadrature precision, on a test
current actually in the trial. A withheld physical circuit should
approach zero under convergence; it is not an equation of the finite
solve. None of these tests uses displacement current.

For example, take the represented 250 km control (circuit 0).
On the full 24-cell current trial the fixed-degree maxima at solved
degrees 48, 60, 72, 84 and 96 are **75.98, 3.22, 0.221, 0.00768
and less than 0.000001 V**. Pair each solve with its own field
instead: the maximum is **below 8 nV across all 20 solves** on
the original control integrations. On the withheld 500 km circuit 7
the corresponding degree-matched maxima are 0.218, 0.150, 3.13,
2.85 and 2.64 mV. They need not decrease monotonically.
The large represented-circuit number was not a failure of Faraday's
law. This distinction does **not** remove the degree-96 discrepancies
above, where the two work definitions already coincide.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/bisected-apex-degree-matched-circuits-20261125.png
   :alt: Degree-matched work is below 8 nV on the represented circuit but rises from 27 to 97 mV on the withheld circuit.

   All curves use the same 24-cell rates and the same 81-drive
   normalization at each degree. Only the measurement changes. The
   two panels have different logarithmic voltage scales. The green
   curves use the common geographic observation with 96 global radial
   source samples; they are not assumed to be converged.
   :download:`Degree-matched work and independent replay on the original
   controls <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-degree-matched-controls-20261125.npz>`.

The same measurement is now available on **all 19 circuits** for
all 20 re-solves. The original 13 controls replay independently to
within 2.6 nV over the 81 drives. The table separates the largest
voltage in the solved field (two left columns) from two *signed*
contributions on a **single** drive (right). That drive maximizes
the independent geographic voltage on the 24-cell rate, and is
chosen separately for each circuit. Only the last two columns add.

.. csv-table:: Six reserved circuits, solved poloidal degree 96, voltages in mV
   :header: "Footprint and separation", "Solved max, 12 cells", "Solved max, 24 cells", "Solved on geographic drive", "Geographic minus solved"

   100 km · apex height,232.62,39.22,−16.20,+107.33
   100 km · longitude,437.27,40.10,+28.70,+27.98
   250 km · apex height,58.90,15.62,+12.15,+36.78
   250 km · longitude,254.85,10.09,−2.31,+22.92
   500 km · apex height,0.7073,0.2007,+0.0925,+24.6820
   500 km · longitude,25.65,1.304,+0.0533,+27.5536

All six reserved native maxima fall on going from the parent to the
full 24-cell trial, though not at every intermediate order. On the
500 km height-separated circuit, the apparent increase from 2.91
to 24.77 mV in the independent voltage is not an increase in the
solved-field defect. Neither measurement is presumed exact. This
result does not transfer to every circuit: the native maximum on
original circuit 10 grows from 34.36 to 100.5 mV.
:download:`Signed, degree-matched results and reconstruction differences,
19 circuits <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-solved-field-circuits-20261125.npz>`.

Why does original circuit 10 get worse? Keep its 250 km footprint
and the full 24-cell current space fixed. Evaluate each solved current
rate in *every* poloidal field degree, keeping the toroidal map fixed.
Writing the voltage as :math:`W x`, the change is exactly
:math:`(\Delta W)x + W(\Delta x) + (\Delta W)(\Delta x)`.
For the 60-to-72 degree step, on the drive giving the largest change,
the signed terms are **+148.64, +0.79 and −65.84 mV**, or **+83.58 mV**
in total. The growing defect is not reproduced by changing just the
rate in the old field. The next two degree steps change the voltage
by at most 16.53 and 1.84 mV. This is convergence *with a fixed
toroidal and current space*, not convergence of the whole model.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/bisected-apex-crossed-250km-20261126.png
   :alt: Signed circuit voltage with field degree and solved rate degree varied independently on one fixed drive.

   The diagonal pairs every solved rate with its own field. Off-diagonal
   entries separate changing the measuring field from changing the rate.
   :download:`Signed operators on all 19 circuits and all 81 drives
   <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-crossed-circuit-fields-20261126.npz>`.

There is a separate geometric check on this calculation. Integrate the
radial magnetic field of the solve on the traced perimeters instead
of contracting the FAC weak loads. On circuits 0, 3, 7, 10 and 18
the two **poloidal** flux-rate measurements agree within **4.4 µV**
on the finest trial, over all 81 drives (within 34 µV over all 20
solves). On a manufactured curved dipole circuit, both formulas
recover the flux from an analytic vector potential: relative errors
below :math:`10^{-9}` with 24 radial source points per panel and
:math:`10^{-12}` for the independent perimeter. This checks the
sign and normalization of the two observers, not the accuracy of the
underlying IGRF magnetic source.
:download:`Perimeter and weak flux observations
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-poloidal-traces-20261126.npz>`.

Where is the unmatched voltage? Keep the earlier independent
geographic worst drive for each of three 250 km circuits. Decompose
their solved voltages by physical apex longitude. Only the poloidal
field has orders above 64 in this solve:

.. csv-table:: Signed voltage on the same drive within each row (mV)
   :header: "Circuit", "Solved total", "Orders 0–64 (P + T)", "Above 64 (P only)"

   4,+61.21,−0.66,+61.87
   10,+99.87,+2.02,+97.85
   11,+101.46,+4.13,+97.34

The bounded compact currents have genuine high-order content; deleting
that field would change their physics. The discriminating re-solve
must enrich both the physical FAC space and the toroidal magnetic
space. The observations in this table are not enforced as constraints.
:download:`Signed longitude spectra and fixed drives
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-250km-longitude-work-20261126.npz>`.

The matched trial keeps all 5,141 currents, adds both real phases
65–80 on each of the 22 existing height profiles, and rebuilds the
toroidal work for **all 5,845 currents**. The original boundary drive
is unchanged. The :download:`poloidal self and mutual work
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-m80-poloidal-work-20261126.npz>`
and :download:`19 independently traced poloidal observations
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-m80-circuit-work-20261126.npz>`
are available. Their agreement on the original 13 circuits is a
two-part-per-million relative operator check for the *added* current
columns, not a bound on the voltage of a re-solved state.
The :download:`magnetic assembly
<../validation/igrf_interface_transmission_2026-10-24/angular_current_switch.py>`
pairs every shell against a separate Poisson inverse. All 191 shells
are complete; their maximum normalized action difference is
:math:`3.94\times10^{-11}`. The geographic observer remeasures old and
new currents with the same source and perimeter rules; it does not
take its magnetic field from the solve.

Two fixed-rate tests distinguish the missing current equations from
the magnetic field used to observe the voltage. On the same three
unit drives and the same 250 km footprints as above, change *only*
the toroidal field from order 64 to 80. Circuit 4 then changes from
+61.21 to +86.87 mV, circuit 10 from +99.87 to +138.53 mV, and
circuit 11 from +101.46 to +132.01 mV. Finer magnetic evaluation
alone does not cancel the discrepancy.
:download:`Independent toroidal work on the three fixed rates
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-medium-shell-m80-action-20261126.npz>`.

The 704 new closed-current tests have **zero applied upper voltage**.
Their signed poloidal plus toroidal work on the *old* rates, however,
is not zero. The largest individual equation on each of the three
drives is the cosine of apex-longitude order 66 on the last
redistribution profile: +170.17 + 70.80 = +240.97 mV, −197.56 −
82.68 = −280.24 mV and −159.64 − 65.46 = −225.10 mV. These numbers
use the unit-current coordinates of the trial, not a basis-invariant
error norm or a prediction of a held-out circuit. They establish
that the old rates do not solve the enriched problem. Only the
re-solves can show whether those missing directions improve Faraday.
:download:`All signed, undriven equations and their physical drives
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-m80-undriven-equations-20261126.npz>`.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/bisected-apex-field-only-and-missing-current-20261126.png
   :alt: A finer toroidal field increases the fixed-rate voltage on all three circuits. The missing current equations peak at longitude order 66.

   Each colour follows one unchanged upper drive. Left: zero is the
   physical Faraday target. Right: the largest amplitude over the
   trial's height profiles, combining cosine and sine in quadrature.
   A current-equation voltage is not itself a circuit measurement.

Circuit 10 illustrates the difference between representing the field
and satisfying the physical condition. At fixed rates its native
voltage moves from +99.87 to +138.53 mV, **closer** to the earlier
independent degree-208 reconstruction (+138.05 mV), but **farther**
from zero. The corresponding field discrepancies do not improve
on both other circuits. This is neither a general field-error bound
nor a substitute for the common-source independent observation.

**What changes after re-solving?** Keep the full poloidal degree-96
and toroidal order-80 field, all upper drives, sheets and mutual
work fixed. Now admit the missing physical current equations. On the
same preselected drives, the following are signed solved-field
voltages in mV; the last column is also given as a worst case over
all 81 drives, not just the preselected one:

.. csv-table::
   :header: "250 km circuit", "FAC 64", "FAC 72", "FAC 80", "FAC 80 · maximum"

   4,77.395,50.735,0.242,5.077
   10,126.478,−8.620,0.601,1.864
   11,121.585,36.660,5.742,16.004

Eliminating only the 704 new rows while the old currents stay fixed
predicts signed changes of −76.49, −123.27 and −117.50 mV; allowing
all the old currents to relax gives −77.15, −125.88 and −115.84 mV.
The restricted correction accounts for 78--80% of the full correction's
*squared magnetic norm* on these three drives. The full change is only
0.052--0.075% of the total magnetic-rate norm. A small field change
can matter greatly to a voltage formed from cancelling components.
No measured circuit voltage entered the right-hand side.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/bisected-apex-field-and-current-resolve-20261126.png
   :alt: The signed three-circuit voltage first grows on changing the field alone, then drops when the added FAC equations are solved.

   Left: each curve stays on one preselected physical drive.
   Right: missing work before re-solving is concentrated at order 66.
   :download:`Matched current rates, signed circuit measurements and energy Grams
   <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-matched-m80-switch-20261126.npz>`.

The field used for the equations and the independently reconstructed
field do **not** yet agree. At independent geographic degree 208 and
eight radial source samples per interval, on each finest-rate worst
drive the voltage budget is as follows (mV):

.. csv-table::
   :header: "Circuit", "Independent total", "Solved total", "Independent minus solved: P", "Independent minus solved: T"

   0 (represented),50.678,0.000,47.851,2.827
   3 (100 km),123.069,−0.186,39.157,84.098
   7 (500 km),93.974,−0.044,93.750,0.267

In particular, circuit 0 is an exact current equation of this discrete
solve, so its 50.68 mV cannot be explained by a missing current
equation on that loop. For circuit 7 the last observation change
(degrees 176 to 208) is at most 0.442 mV over all drives, but changing
the physical radial source integration from four to eight points moves
its voltage operator by 95.22 mV. On circuit 3 the degree change is
170.78 mV and the source integration change is 68.63 mV. Neither
increment bounds the continuum remainder. The independent upper
affine voltage lies within 0.585% of its applied scale in every
tested group on these rates. These results isolate a genuine
current-space defect and a distinct field-reconstruction discrepancy;
they do not certify the switch or justify a time-dependent run.
:download:`Common eight-point independent field
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-m80-independent-q8-0_3_7-20261126.npz>`;
:download:`four-point control
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-m80-independent-q4-0_3_7-20261126.npz>`;
:download:`independent upper boundary
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-m80-independent-upper-20261126.npz>`.

On circuit 3, keep the maximizing drive of the common geographic
measurement fixed. The poloidal field contributes **+45.52 mV**
above apex-longitude order 64. The joined toroidal field has no
orders there. In particular, orders 65--80 contribute +49.07 mV,
81--96 contribute −3.64 mV, and all higher sampled orders contribute
about +0.09 mV. This accounts for most of the +62.86 mV *solved*
voltage, not most of the +157.04 mV *geographic* voltage.
Two separate meridian and longitude integrations (257 and 321
longitudes) give full poloidal voltages differing by less than
0.1 microvolt on all three control drives. The signed
contributions near the cutoff can cancel; they are not positive
error norms or a prediction of what a new solve would do.
See the :download:`poloidal work by apex order
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-voltage-spectrum-P-20261125.npz>`
and its :download:`independent sampling control
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-voltage-spectrum-Pcheck-20261125.npz>`.

What accounts for the other **+17.33 mV** within orders 0--64?
Change only the radial *test*, keeping its integrated current equal
to one at each end. On the 24-cell height space actually in the solve,
the signed voltage is **0.000012 mV**. A 48-cell test on the same
magnetic field recovers **+17.06 mV**. On all three circuits every
partial sum for the 24-cell tests is below 0.060 microvolts, and the
sum over the actual lobe and all sampled longitudes reproduces the
native magnetic work within 0.055 microvolts. Thus, for this
particular finite solve and drive, the difference from the explicitly
represented periodic test has two measurable parts. The **whole**
trial also contains compact currents with Fourier tails. Indeed,
circuit 0 is represented exactly, but its +0.214 mV above order 64
cancels −0.214 mV within that band. Nonzero high-order work alone
does not prove that a current is absent. Nor does this partition
remove the geographic reconstruction error or predict a new rate.
Download the :download:`signed radial and angular partition, both
magnetic components
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-voltage-diagnosis-20261125.npz>`.

Radial source and field checks
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

One specific source error is too small to account for 0.05295 V.
On the actual 24-cell rate, change the radial source quadrature of
the 83 original mapped FAC/sheet columns from 160 to 240 points.
At fixed native field and angular source rule, no original loop's
poloidal voltage changes by more than :math:`1.89\times10^{-8}` V
over the 81 normalized drives. This does not test other current
families or the global radial interpolant used by the geographic
observer. See the :download:`inherited-current source control
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-mapped-source-radial-control-20261125.npz>`.

To separate source sampling from field resolution, keep the
perimeters, 5,141 current rates, drive and geographic degree 96
fixed. At 144 instead of 96 radial source samples, the radial
Green field minus native work becomes **+0.00232 V** on circuit 7
(previously +0.05295 V). With that same 144-sample current,
changing the field from 14 to 28 spline panels changes its voltage
by only +0.00028 V on this drive. The 28-panel field agrees with
the analytic Green result to within **0.000123 V over all 81
drives** on this circuit. This identifies sensitivity to the
radial representation of the current in the observer; agreement at
one finer sampling does not establish radial convergence. On the
narrower circuit 3 the same 14-to-28 field change is as large as
0.0259 V across drives. See the :download:`three radial fields
on identical current samples
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-poloidal-radial-spaces-20261125.npz>`.

A manufactured check fixes the radial sign and normalization
independently of those data. Use :math:`s(r)=(r-I)(R-r)` on both
degrees 2 and 5, prescribe :math:`j_{\rm DF}` from
:math:`-s''+\ell(\ell+1)s/r^2=-rj_{\rm DF}`, and evaluate
:math:`B_r=\ell(\ell+1)s/r^2` on two unequal, oppositely oriented
perimeters. The Green integral and reciprocal radial work reproduce
the analytic normal-field measurements in this smooth case. This
checks the implementation of the identity, not the integration
accuracy of nonsmooth IGRF currents.

An interior turning point gives a separate check without increasing
the harmonic degree. Manufacture
:math:`s=(r-I)(c-r)_+^{3/2}` at :math:`c=1.314`.
Both :math:`s` and :math:`s'` vanish at the cutoff: there is an
integrable :math:`1/\sqrt{c-r}` current below it, no delta current,
and an exactly zero magnetic field above it. For each physical
source interval ending at :math:`h`, interpolate
:math:`\sqrt{h-r}\,j_{\rm DF}` only inside that interval. Integrate
it against the analytic zero-normal Green kernel, splitting its
two branches at the observing radius. This changes neither the
current basis nor the boundary conditions. On radii
1.07, 1.19, 1.30, 1.37 and 1.46 (degrees 2, 5 and a second order
of degree 5), the relative field error is 0.257 with 96 global
samples, versus 0.00595 and 0.0000104 with four and eight samples
on each of the two intervals. This demonstrates a failure mode of
global source interpolation; it does not give an IGRF error bound.

The same check reaches the highest geographic observation degree.
On the actual 34 source intervals, with the manufactured cutoff at
the apex knot 1.320081, the largest sampled relative field error
over degrees 1, 2, 5, 64, 96, 176 and 208 is
:math:`2.58\times10^{-4}` with four samples per interval and
:math:`2.37\times10^{-9}` with eight. Both radial boundary values
vanish exactly. This tests the Green rule on a known current; it
does not assert that the actual IGRF source is resolved by this rule.

For the actual currents, four samples per source interval are **not**
sufficient evidence of convergence. Keeping all 5,141 currents, the
common perimeters and geographic degree 208, the worst complete
voltages on circuits 0, 3 and 7 become **0.0868, 0.2577 and 0.1736 V**,
versus 0.0129, 0.1570 and 0.0588 V with the global 96-sample poloidal
source and previous toroidal radial rule. On the new maximizing drives
the poloidal changes are +0.0895, +0.1283 and +0.2021 V; the
corresponding toroidal changes are all below 0.0010 V in magnitude.
Almost all the poloidal change is in degrees 1--144. These comparisons
change integration, not the solved rates. See the :download:`complete
four-sample operator and normalization
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-support-switch-q4-0_3_7-20261125.npz>`.

Hold the geographic degree at **96** and double the source samples
per interval from four to eight. On circuit 7's original maximizing
drive the Green-minus-solved poloidal voltage moves from −111.90 to
−58.31 mV. Over all unit drives the norm of the signed change is
95.06 mV there (41.36 and 68.30 mV on circuits 0 and 3). Thus
source integration is not yet converged at the *solved degree*;
one cannot assign this discrepancy to higher spherical harmonics.
This is poloidal work, not the total Faraday defect. See the
:download:`eight-sample same-degree measurement
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-support-green-q8-20261125.npz>`.

This source change is also present at geographic degree **208**:
41.36, 68.31 and 95.06 mV on the same three circuits. On each
change-maximizing drive, the signed contribution from either
145–176 or 177–208 is below 0.004 mV. In contrast, hold the *four-point
current samples* fixed and change the radial field. The 14-panel
spline differs from its analytic radial Green field by 6.10, 26.28
and 1.31 mV; with 28 panels those differences are just **0.026,
0.397 and 0.119 mV**. These are maxima over the 81 drives. A good
radial field for a given current interpolant is not evidence that
the current interpolant itself is accurate.
:download:`Source integration at degree 208
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-support-poloidal-q8-0_3_7-20261125.npz>`;
:download:`same-current spline and Green integrations
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-panel-field-q4-20261125.npz>`.

Repeating the radial-field comparison at eight source samples gives
28-panel-minus-Green maxima of 0.069, 0.409 and 0.093 mV. Changing
the source sampling moves *both* radial fields by essentially the
same amount; the change of their difference is below 0.16 mV.
Keeping signed contributions on *one drive per circuit* locates
where the change occurs. On circuit 7, heights of 96–191, 955–1,146
and 1,719–1,911 km **above the lower sheet** contribute +24.93,
+29.45 and +29.00 mV. Across all 34 intervals the signed sum is
+95.06 mV; the sum of absolute contributions is 171.14 mV. On
circuit 0 the 955–1,146 km interval alone gives +38.14 mV, while
its two neighbours give −17.92 and −14.77 mV. This is not an error
confined to metre scales at a sheet. Nor are these differences a
bound on the eight-sample error.
:download:`Signed interval, radial-field and mixed-error operators
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-radial-interval-budget-20261125.npz>`.

At fixed degree 96, repeat the independent Green-source measurement
on intervals 1, 9, 17 and 21 with twelve rather than eight samples
per interval. On the unchanged 500 km drive the four signed changes
are +0.043, −0.008, −0.002 and less than 0.001 mV in magnitude for
the last interval. Their sum changes by +0.033 mV; the norm of the
summed change over **all 81 drives** is 0.049 mV. For comparison the
four-to-eight-sample change was +98.34 mV on this same drive. From
twelve to sixteen samples the largest summed change on any of the
three circuits, over all drives, is only **0.051 microvolts** (rounded
up). Thus these four interval contributions have stabilized for
this comparison. This does not bound the other 30 intervals, the
toroidal field, or the geographic angular tail. The six signed current
families reproduce the independently contracted total; their large
individual voltages must not be interpreted as separate observables.
:download:`Eight-point interval measurements
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-four-intervals-q8-20261126.npz>`
and :download:`twelve-point measurements
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-four-intervals-q12-20261126.npz>`;
the :download:`sixteen-point control
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-four-intervals-q16-20261126.npz>`
uses the same rates and perimeters.

.. _igrf-inner-fac-source:

Locating the lower source-integral error
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The first four selected intervals did **not** include the one touching
the lower ionosphere. The wider scan exposes a very different error
there. Keep the earlier 5,141-current rates fixed and use the same
physical degree-208, eight-point maximizing drive on the 500 km
circuit. Replacing **only** the degree-1--96 poloidal source integral
in interval 0 (radius 1.020216--1.035209, from the sheet to about
96 km above it) by its twelve-point value changes the signed voltage by
**−93.69 mV**. Across all 81 drives this single substitution reduces
the complete loop maximum from **96.09 to 3.64 mV**. It is a controlled
substitution, not a re-solve or an uncertainty bound. On the same drive
intervals 0--23 together give −93.76 mV. Their combined change on
the represented circuit is −50.76 mV, of which −50.72 mV is interval
0. Increasing the order in interval 0 from 12 to 16 now changes
the 500 km voltage operator by only **0.1335 mV**, compared with
93.73 mV from 8 to 12; its substituted maximum is **3.55 mV**.
On circuit 3, the corresponding substitution still leaves **164.29 mV**.
A large resolved circuit can be sensitive to a near-sheet integral
without asking for a pointwise field. This is not evidence for one
error common to every footprint.
:download:`Twelve-point signed integrals including the lowest interval
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-source-intervals-rest0-q12-20261126.npz>`
and :download:`sixteen-point lowest-interval control
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-lowest-source-q16-20261126.npz>`.
From sixteen to :download:`twenty-four points
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-lowest-source-q24-20261126.npz>`
the operator changes by less than 0.0070 mV on every one of these
three circuits.

The :download:`complete scan of all 34 intervals
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-complete-source-q8-q12-20261126.npz>`
confirms the localization on the earlier rates. The summed change
from the other 33 intervals has operator norm 0.24, 0.88 and 0.58 mV
on circuits 0, 3 and 7. Replacing the degree-96 poloidal source on
*all* intervals by its twelve-point value leaves 17.28, 164.24 and
3.50 mV on the same three circuits. This still leaves the higher
angular degrees and the toroidal reconstruction unchanged.

Repeat the lowest-interval test **on the new rates**, retaining the
regular closed FAC, its logarithmic part, the two caps and the two
directed separating sheets as six separate contributions. Their
signed sum at eight points reproduces the archived mapped-current
integral on the original rates. On the finest re-solve the change on
the wide loop's original maximizing drive is **−93.83 mV**, all from
the regular closed FAC to the precision shown. Three bisections toward
the sheet with eight samples on each subinterval agree with sixteen
points on the unsplit interval within **0.009 mV** in operator norm
on all three loops. Increasing the meridional source quadrature from
192 to 256 at fixed radial nodes changes the voltages by less than
0.00002 mV.

.. csv-table:: Maximum over all 81 unit drives (mV), unchanged finest rates
   :header: "Circuit", "Complete degree-208 eight-point observer", "Refine only the lowest mapped degree-96 poloidal source"

   0 (represented),50.678,35.462
   3 (100 km),123.069,115.655
   7 (500 km),93.974,1.695

On the **new** maximizing drive for the 100 km circuit, the solved
voltage is +0.137 mV; the independent-minus-solved poloidal and
toroidal contributions are +15.139 and +100.379 mV. The uppermost
geographic band (degrees 177--208) alone adds +23.77 mV to the
toroidal part on that same drive. A change in the poloidal source
integration cannot fix that angular discrepancy. The comparison is a
controlled substitution, not a full finer degree-208 measurement.
:download:`Six signed source contributions on all four sets of rates
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-innermost-physical-FAC-quadrature-20261126.npz>`.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/bisected-apex-inner-source-and-ribbon-20261126.png
   :alt: Refining the first source interval reduces the 500 km defect to 1.70 mV, but the 100 km defect remains large and is predominantly toroidal.

   Left: each point maximizes the total defect over all 81 drives;
   open symbols subdivide the interval three times at fixed order.
   Right: the terms add because they use *one* drive, the one that
   maximizes the final 100 km defect.
   :download:`Physical drive vectors and signed voltage budget
   <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-inner-source-voltage-budget-20261126.npz>`.

To reproduce the local test:

.. code-block:: bash

   v=docs/validation/igrf_interface_transmission_2026-10-24
   scratch=$(mktemp -d)
   export PYTHONPATH=.:src:../kompe/src
   python "$v/inner_fac_source.py" "$v" "$scratch/lowest-fac" \
       --rule 8 0 192 --rule 12 0 192 --rule 16 0 192 \
       --rule 8 1 192 --rule 8 2 192 --rule 8 3 192 --rule 8 2 256
   python "$v/inner_fac_source.py" "$v" "$scratch/budget" --compare "$scratch/lowest-fac.npz"
   python "$v/plot_periodic_current_validation.py" inner-fac "$scratch/budget.npz" "$scratch/source-and-ribbon"

To isolate the toroidal discrepancy without increasing the simulation
resolution, compare two shell Poisson fields on the geographic
observer's *same* 299 radial samples. Both rules act on all solved
FACs and sheets; only the angular field and its quadrature change.
The packet retains the signed contribution from each shell, not
just the final maximum. As a separate replay on native shell 63
(radius 1.24135), the three independent toroidal work rows agree
with the archived squared-field assembly to within
:math:`1.4\times10^{-14}` relative row norm.

.. code-block:: bash

   sol="$v/bisected-apex-matched-m80-switch-20261126.npz"
   python "$v/angular_current_switch.py" ribbons "$v" "$sol" "$scratch/T-original" \
       --paths 0 3 7 --field-rule 48 80 288 10 --radial-order 8
   python "$v/angular_current_switch.py" ribbons "$v" "$sol" "$scratch/T-refined" \
       --paths 0 3 7 --field-rule 64 88 384 12 --radial-order 8

.. _igrf-ribbon-angular-work:

**Does truncating the footprint explain the toroidal error?** A smooth
100 km circuit need not be well represented by geographic degree 208
just because the actual current is smooth. Let :math:`g` be the net
signed flux density of the test circuit's two pairs of traced legs
on one shell, per unit solid angle. For Schmidt harmonics write
:math:`G_{\ell m}=\int gY_{\ell m}\,d\Omega` and
:math:`\omega_\ell=4\pi/(2\ell+1)`. Since the test has zero net
charge, the energy of its Poisson field through degree :math:`L` is

.. math::

   E_L = \sum_{1\le\ell\le L,m}
       \frac{|G_{\ell m}|^2}{\omega_\ell\,\ell(\ell+1)}.

The remaining energy is at most
:math:`(\int g^2\,d\Omega-\sum_{\ell\le L,m}|G_{\ell m}|^2/\omega_\ell)
/((L+1)(L+2))`. Integrate the squared density in the physical
area measure, including footprint overlap; do not square a delta
sheet. At four radii (1.08, 1.24135, 1.35 and 1.45), the fraction of
the 100 km test field's energy omitted beyond degree 208 is respectively
**1.763–1.772%, 0.557–0.559%, 0.234–0.236% and 0.129–0.131%**.
On the 500 km test it is below **0.000004%** at all four.
These are bounds on the *test field*, with integrals checked on three
quadratures, not percentages of the actual Faraday voltage.
:download:`Footprint energy and physical density on the four shells
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-finite-footprint-angular-energy-20261126.npz>`.

For a signed voltage keep the solved currents and drive fixed.
Let :math:`\psi_h` solve the joined-shell angular Poisson problem
for the **actual** currents. Measure :math:`B_h=\int g\psi_h\,d\Omega`
and :math:`B_{h,L}=\int(P_Lg)\psi_h\,d\Omega` on that *same* field.
Let :math:`B_L` instead use the independent geographic Poisson field
of these currents through degree :math:`L`. The two contributions

.. math::

   B_h-B_L = (B_h-B_{h,L}) + (B_{h,L}-B_L)

distinguish omitted footprint harmonics from disagreement **inside**
the shared band. Neither term is an electric-boundary correction.
On native shell 63, solving for the physical current and solving
instead for the test circuit give the same uncut, radially weighted
work within :math:`4.1\times10^{-7}` mV on all nine circuit/drive
pairs. On its own preselected drive, circuit 3 has signed
:math:`B_h-B_{h,208}=-0.231` mV on this shell; on circuit 7 it
is below 0.0001 mV. A shell contribution is not the entire
circuit voltage. :download:`Signed same-field test, including three
independent angular sampling rules
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-T-field-spectral-cuts-shell63-20261126.npz>`.

The independent field had a **source-integration error inside that
common band**. At degree 208 the original geographic-minus-projected
field on shell 63 gives −1.45019 mV on the narrow circuit's fixed
drive. Re-integrating the current on the same traced lines gives
−0.00257 mV. Of the +1.44762 mV change, +1.44764 mV is from the
localized **upper-connected cap** currents. The original mapped FACs
and sheets, new closed currents, regular cap modes and smooth closed
currents do not supply the correction. This is magnetic work from
the volume current, not a change to the upper electric load.

The cap footprints are products of an angle profile and a longitude
profile. The old observer integrated the geographic test field by
tensor Gauss quadrature over each patch. Some patches span more than
half a longitude circle. At a fixed meridional Gauss rule, sample
the field around a whole traced ring, Fourier-transform it, and pair
it with the *analytic* sine and cosine moments of the compact profile.
The signed return through the reference patch is unchanged. The
field on an IGRF ring is not assumed band-limited: vary its longitude
sampling independently. On all nine selected circuit/drive pairs the
80-by-513 ring rule and the 160-by-160 direct rule agree within
:math:`10^{-9}` mV on this shell. The 96-by-641 ring rule keeps the
original 96-point **meridional** rule and gives the same answer.
This isolates the error to longitude quadrature, with neither a new
physical parameter nor a higher simulation degree.
:download:`Independent direct and periodic cap integrals
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-cap-ring-longitude-shell63-20261126.npz>`.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/bisected-apex-cap-closure-and-footprint-cutoff-20261126.png
   :alt: Refining current integration removes over 98 percent of the shared-band difference at four shell radii; the footprint cutoff has its own signed contribution.

   Circuit 3, one fixed drive. Left: absolute difference between the
   two fields *within* degree 208, per unit dimensionless radius.
   The four samples do not constitute a radial integral. Right: the
   signed pieces on one shell with its actual radial weight. The
   footprint cutoff is projected minus uncut; the shared-band difference
   is independent geographic minus projected joined-shell field.
   :download:`Original shared-band measurements
   <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-T-shared-band-source-resolved-shells-20261126.npz>`,
   :download:`refined independent sources
   <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-T-shared-band-source-finer-resolved-shells-20261126.npz>`
   and :download:`independently refined joined-shell field
   <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-T-field-finer-spectral-cuts-resolved-shells-20261126.npz>`.

**Integrated result, same 81 physical drives.** Re-integrate all 1,695
localized cap currents in both magnetic components on the geographic
observer's unchanged radial rules (272 poloidal and 299 toroidal
shells). Retain the earlier, non-overlapping correction to the regular
mapped FAC on the lowest radial interval through degree 96. The full
degree-208 circuit maxima on the finest rates are:

.. csv-table:: Maximum over drives after each controlled replacement (mV)
   :header: "Circuit", "Lowest FAC interval only", "Also replace cap source"

   0 (represented),35.462,35.452
   3 (100 km),115.655,99.579
   7 (500 km),1.695,1.696

Changing the ring integration from 64 meridional samples and 385
longitudes to 80 and 513 changes the narrow-loop **operator** by
0.00324 mV over all 81 drives; this is not just agreement between two
maxima. On the earlier fixed drive, the cap correction is −10.61 mV
poloidal and −16.22 mV toroidal, leaving 88.83 mV. On the *new*
maximizing drive, the native voltage is +4.425 mV, the poloidal field
difference +10.195 mV and the toroidal difference +84.959 mV.
The last geographic band (degrees 177–208) changes the toroidal
voltage operator by 144.11 mV on circuit 3, but only 0.442 mV on
circuit 7. Thus the old cap quadrature was inaccurate, but correcting
it **does not validate** the narrow-loop measurement.
:download:`Complete signed budget and both ring-rule operators
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-ring-source-switch-budget-20261126.npz>`.

Does the degree-96 limit on the near-sheet correction matter?
Repeat it in disjoint geographic bands through degree 208. On circuit
3 the eight-point versus subdivided changes have norms 61.187 mV
through degree 96, 0.0375 mV at 97--144 and below 0.0003 mV in
each of the two remaining bands. Adding the signed rows before
maximizing gives **99.583 mV** instead of 99.579 mV. This rules out a
missing high-degree correction to this particular mapped-current
integral, not other poloidal errors.
:download:`Measured source bands <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-inner-FAC-spectral-0_3_7-20261126.npz>`;
:download:`full-band voltage budget <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-ring-and-spectral-source-budget-20261126.npz>`.

Independently change the radial source order from 8 to 12 over the
**entire gap**. Use the same 80 by 513 cap rule; replace the
near-sheet mapped integral relative to each rule's own baseline,
not twice relative to order 8. At geographic degree 208 the three
maxima change from (35.45, 99.58, 1.70) to **(35.28, 99.33, 1.50)
mV**. The norms of the differences between the voltage operators
are (0.362, 0.904, 0.625) mV across all 81 drives. On circuit 3
the separate operator differences are 0.880 mV poloidal and
0.071 mV toroidal. On the represented circuit 0 the independent
voltage still grows from 17.93 to 35.28 mV as FAC order goes from
64 to 80, even though its solved voltage is zero to numerical
precision. The held-out 250 km trend is not universal.
:download:`Complete 12-point signed voltage budget
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-ring-spectral-source-budget-q12-0_3_7-20261126.npz>`.

**Toroidal field: radial sampling versus angular cutoff.** Apply the
unchanged solved currents to the same joined-shell magnetic trial on
the geographic observer's 299 contributing radii and weights.
Relative to the original radial integration, the voltage operator
changes by at most 0.115, 0.351 and 0.387 mV on circuits 0, 3 and 7.
On circuit 3's fixed pre-cap-correction drive, the independently
reconstructed degree-208 toroidal field still differs from this
same-radius joined field by **+84.10 mV**. This is not the newer
drive that maximizes the cap-corrected total.
:download:`Full-radius joined-field measurement on all 81 drivers
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-T-ribbon-native-48-m80-common-q8-20261126.npz>`.

The toroidal discrepancy can now be split over the **entire gap**.
First keep the joined field fixed and truncate the circuit footprint
at geographic degree 208. Then keep that same footprint and replace
the joined field by the independent field from the physical currents.
Use the same 299 radii and weights for both steps, accumulating signed
work. Each row is on its own fixed pre-cap-correction drive, not a
maximum over drives. All entries are integrated voltages in mV:

.. csv-table::
   :header: "Circuit", "Truncate footprint", "Change field within band", "Both changes"

   0 (represented; 250 km),−0.970,+10.672,+9.702
   3 (held out; 100 km),+84.244,−0.145,+84.099
   7 (held out; 500 km),+0.005,+0.034,+0.039

On circuit 3 the two independent toroidal reconstructions agree to
0.145 mV when measured in the same band: the 84 mV difference was
almost entirely due to filtering a narrow footprint. On circuit 0
the opposite is true: a genuine 10.672 mV **field** difference
persists inside the common band. Removing high degrees from both
measurements is a diagnostic, not a fix or an acceptance criterion.
The two independent ways of integrating the unfiltered joined field
agree within 0.000025 mV for all nine circuit/drive pairs.
:download:`Signed toroidal decomposition at every contributing radius
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-T-angular-work-budget-common-q8-20261126.npz>`.

On the represented circuit, measure the field of each of the original
five compact FAC pairs separately. For the independent field, integrate
the signed current at the actual shell crossings and invert the
spherical Laplacian through degree 208. Measure the joined-shell fields
of those same five currents in that **same** band, then apply the saved
rates. At radii 1.08, 1.24135 and 1.35 the five pairs give +42.08,
+28.78 and +4.83 mV per unit reference radius; the complete field
differences there are +42.44, +28.81 and +4.87. Most is the control's
own compact pair (+44.59, +30.11 and +5.11 before the other four).
The same five contribute less than 0.010 mV per unit radius on the
narrow circuit's fixed drive at all four sampled radii. A signed
contribution at one radius is not an integrated voltage or a
correction to an evolution matrix.
:download:`Crossing-based and joined fields, one compact pair at a time
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-five-compact-T-field-20261126.npz>`.

Which resolution misses that field? Hold all 5,845 current rates
fixed. At the three radii above the complete represented-control
difference **within degree 208** changes as follows (mV per unit
reference radius, not integrated loop voltages):

.. csv-table::
   :header: "Magnetic longitude order", "1.0800", "1.24135", "1.3500"

   80,+42.454,+28.823,+4.869
   112,+12.822,+8.595,+1.463
   144,+0.011,+0.013,+0.003

All three field trials use 80 meridional panels. With longitude
order fixed at 80, increasing to **128** meridional panels changes
each entry by less than 0.003 mV per unit radius. At order 112,
changing the assembly longitude quadrature from 288 to 512 samples
changes the lowest-shell measurements by less than 0.0003 mV per
unit radius on all nine circuit/drive pairs. This isolates angular
field resolution on these probes. It does not show that all 81
drivers or the integrated work at order 144 are converged. A change
to the solved magnetic field must include its mutual work with all
currents, not a replacement of one self-inductance or observed voltage.
:download:`Meridional refinement at order 80
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-T-same-drive-shell-field-128-m80-20261126.npz>`;
:download:`order-112 fields
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-T-control-shell-80-m112-v512-20261126.npz>`;
:download:`order-144 fields
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-T-control-shell-80-m144-v512-20261126.npz>`.

**Put the missing field into the magnetic work.** At each radius use
the same surface Poisson form, geometry, knots and quadrature for
orders 80 and 140 in apex longitude. For each of the five original
compact current pairs with support on that sphere, subtract its
order-80 solution from its order-140 solution. The difference is
energy-orthogonal to the original field space by the two Galerkin
equations. Orthonormalize these differences using the integral of
their Cartesian gradients, not a subtraction of total energies.
No FAC amplitude, circuit measurement or fitted voltage enters this
choice of magnetic fields.

For an added field :math:`\phi_i`, let
:math:`W_{ij}=\sqrt{w_r}\,\langle j_j,\phi_i\rangle` be its work
on physical source :math:`j_j`, and
:math:`F_{ik}=\sqrt{w_r}\,L_k(\phi_i)` its flux through circuit
:math:`k`. Stack these rows over radius. The added toroidal magnetic
Gram is :math:`W^T W` and the circuit-work increment is
:math:`F^T W`. This changes the self **and mutual** work with all
5,845 sources, including both sheets. The 15 near-cancelling source
combinations are integrated as physical differences. The poloidal
field and both boundary laws stay fixed in this test.

At the native sphere :math:`r=1.24134618`, compare this enrichment
with independently reconstructing the *complete* order-140 field.
Across all 81 drives the represented circuit's change has norm
0.142197 mV **on this weighted shell**; the difference between the
two changes has norm 0.00000088 mV. The equality is expected for
the circuit dual to the compact current used in the enrichment.
It is **not** expected for a general circuit: on held-out circuit
3 the respective changes have norms 0.000318 and 0.033760 mV.
Increasing only the order-140 field's longitude quadrature from
288 to 512 samples changes its seven observed shell contributions
by at most 0.0000041 mV across **all** currents and drives tested.
This tests the assembly, not whole-gap Faraday convergence.
:download:`Compact-field work on this sphere
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-compact-field-m140-20261126.parts/s063-064.npz>`;
:download:`independent full order-140 measurement
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-compact-control-shell63-m140-v288-20261126.npz>`.

The independent geographic observer retains the **work per physical
current**. Substitute the refined cap work and the separately
integrated lower FAC source interval in their own columns, then
apply the newly solved rates to the signed poloidal and toroidal
rows. Do not transfer a voltage correction from the previous
solution. On the original solution this procedure reproduces both
components across all 81 drives, three current spaces and eight
circuits to within 0.000015 mV in drive-operator norm.

.. _igrf-compact-field-resolve:

**Whole-gap re-solve, unchanged upper and lower laws.** At the switch
the lower electric-field increment is zero, so the target is zero
*total* flux-rate voltage on a closed ideal circuit. Neither magnetic
component must vanish separately. The following are operator maxima
over the same 81 physical upper drives (0.15 mV/m RMS), measured at
geographic degree 208. Only the current longitude limit changes
between the last three columns. The original column uses the old
toroidal field at current order 80. Circuit 0 is represented; all
other listed circuits are held out. A small native residual on
circuit 0 would not be an independent Faraday result.

.. csv-table::
   :header: "Circuit · width", "Original 80 (mV)", "Enriched 64", "Enriched 72", "Enriched 80"

   0 · 250 km,35.279,11.793,12.219,11.755
   3 · 100 km,99.326,163.952,180.911,99.320
   4 · 250 km,7.650,131.020,72.676,7.640
   10 · 250 km,3.982,125.656,11.744,3.312
   11 · 250 km,20.923,115.903,45.720,21.078
   16 · 250 km,8.312,32.931,15.252,8.021
   7 · 500 km,1.497,2.948,1.933,1.498
   18 · 500 km,1.508,1.512,1.506,1.506

On the respective order-80 maximum drives the signed decomposition
is **native total + poloidal reconstruction difference + toroidal
reconstruction difference**. Circuit 0 gives 0.000 + 9.457 + 2.298
= 11.755 mV. Circuit 3 gives 4.312 + 10.075 + 84.933 = 99.320 mV;
circuit 11 gives 11.315 + 6.652 + 3.111 = 21.078 mV. Changing
only source integration from 8 to 12 points moves the *entire*
voltage operator by 0.362, 0.904 and 0.625 mV on circuits 0, 3
and 7. These are measured differences, not upper bounds.

In the five upper-circuit groups the defect is 0.102–0.585% of
applied voltage. On 96 finite enclosures (both legs, three radii)
the largest current defects, relative to the largest transported
current in each region, are **0.793%, 19.957%, 0.303%** for cap,
closed and separator-crossing patches in the *actual enriched
field*. The independent 128-panel field gives **0.00101%, 0.903%,
0.00151%** on precisely the same rates. Increasing resolution in
the observer is not the same as using that field in the solve.

The limiting closed enclosure in the actual field is patch 49 on
leg 1, at radius 1.12, with a **2,413 km perimeter**. Hold this
patch and its worst physical upper drive fixed. At meridional panel
counts 64, 80, 96, 112 and 128 (same longitude order 88 and integration
rule) its signed error is **9.60, 4.05, 2.83, 1.23 and 0.83%** of the
closed-region current scale. In the actual enriched field its signed
19.957% splits as +12.093 from retained parent currents other than
the five original pairs, +0.009 from those five pairs, +9.725 from
the local closed patch currents, −1.867 from the bisected apex
profiles and −0.003 from added longitude orders. The attribution
is in physical source coordinates; regrouping nearly cancelling
source differences changes the individual terms but not their sum.
This locates a meridional field error on a finite observable,
not an unresolved point value immediately next to a sheet.
:download:`Signed source and field breakdown on the fixed patch
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-compact-incremental-closed-patch-budget-20261126.npz>`.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/bisected-apex-compact-incremental-circuits-and-currents-20261126.png
   :alt: Old and enriched switch rates, comparing eight physical Faraday loops and magnetic circulation on wholly closed patches.

   The compact fields chiefly repair the represented 250 km control
   (asterisk). The two columns of points in each magnetic-circulation
   control compare the original and the enriched *rates*; changing
   the meridional *field* has the larger effect on the closed patches.

**Resolve the energy change before judging its sign.** Directly
subtracting the boundary works of two separately solved large systems
gave an apparent negative work drop, about 100% error relative to
the signal. The signal is at most four parts in ten billion of the
old rate energy (generalized eigenvalue). Use the exact difference of
the two equations,
:math:`H_1\delta X=-W^TW X_0\,,\quad X_1=X_0+\delta X`.
Measure :math:`E^T\delta X` independently on the upper currents and
:math:`(W X_0)^T(W X_1)` on the shell fields, keeping signed mutual
terms for all 81 drives. Their operator-norm discrepancy is 0.374%,
0.130% and 0.156% **of this change** on the three current trials.
Direct total and incremental re-solves differ by at most 0.080 mV
in the order-80 native circuit operators. The rate-work check does
not establish a time-dependent energy balance. Neither the independent
100 km flux nor the circulation on closed patches has passed.

:download:`Three re-solved current rates and their increments
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-compact-incremental-switch-20261126.npz>`;
:download:`independent 100/250/500 km voltages
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-compact-incremental-independent-q12-0_3_7-20261126.npz>`;
:download:`withheld and reserved circuits
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-compact-incremental-independent-q8-4_10_11_16_18-20261126.npz>`;
:download:`signed upper and magnetic rate work
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-compact-incremental-energy-audit-20261126.npz>`;
:download:`actual circulation
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-compact-incremental-actual-currents-20261126.npz>`;
:download:`independent circulation
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-compact-incremental-independent-currents-20261126.npz>`.

At those same 299 radii, change the joined magnetic-field rule from
48 meridional panels and longitude order 80 to 64 and 88, with the
correspondingly finer source quadrature. The voltage-operator changes
are at most (1.872, 4.872, 0.071) mV on circuits 0, 3 and 7. On
their fixed pre-cap drives the signed changes are (+0.445, −0.165,
+0.037) mV. The geographic-minus-joined differences on the first
two drives are then +9.26 and +84.26 mV. This is a reconstruction
comparison on the same currents, not a re-solve of their evolution.
:download:`Full-radius refined shell field
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-T-ribbon-refined-64-m88-common-q8-20261126.npz>`.

To distinguish truncating the measurement from a field discrepancy,
integrate the actual volume and sheet currents at degrees 208, 256,
320 and 384. Compare with the voltage of the *unfiltered* joined field
on the **same** 100 km footprint and fixed drive. These are signed
shell densities in **mV per unit reference radius**, not loop voltages:

.. csv-table::
   :header: "Radius", "208", "256", "320", "384"

   1.0800,+542.23,+345.59,−8.19,−14.41
   1.2413,+49.24,−24.09,−12.85,−5.20
   1.3500,−14.05,−7.82,−1.66,+0.03
   1.4500,+0.46,+0.09,−0.17,−0.11

The decrease in magnitude from 208 to 384 occurs on all four shells
but is not monotone. If the joined field is also measured inside the
degree-384 band, the differences are instead +1.14, −0.77, −0.46
and −0.10 on the same drive. The two cap integration rules agree
within :math:`6\times10^{-7}` mV per unit radius across all four
degrees and nine circuit/drive pairings. This bounds their numerical
difference, not that of every source or the complete radial integral.
:download:`Independent physical-source and same-field angular checks
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-T-ring-source-through384-resolved-shells-20261126.npz>`.

**Why can one source interval change a 250 km circuit by 412 mV?**
On circuit 11 choose the normalized upper drive maximizing the
previously measured near-sheet source correction. Reconstruct its
original regular closed FAC forward on independent radii, before
measuring any voltage. On this drive that one current family in
the first interval alone contributes about **69,706 V**; it is not
the total physical loop voltage. Six parts per million in that
contribution matter to the cancelling total. The original 8-, 12-
and 16-sample errors on this term are −411.94, −0.64 and +0.0043 mV
against a 32-sample reference. A 48-sample reference changes that
contribution by only 0.0000027 mV. The forward calculation also replays
the independently assembled source-work rows. Clustering eight
samples towards both ends improves the current norm but still gives
+253.06 mV voltage error; at twelve samples it does worse than the
original rule. There is no evidence to replace the model's radial
coordinate on that basis.
:download:`Physical current interpolation and signed work
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-lower-FAC-interpolation-C11-q32-20261126.npz>`;
:download:`finer independent reference
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-lower-FAC-interpolation-C11-q48-20261126.npz>`;
:download:`separate six-family work on all five held-out circuits
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-inner-FAC-4_10_11_16_18-20261126.npz>`.

Do the large, nearly cancelling current coordinates invalidate this
diagnosis? Test the two leading closed families on exactly the same
traced lines. The mapped family supplies :math:`\alpha`; convert it to
current per unit apex and longitude before adding the 85 distributed
return densities in that same measure. On the fixed circuit-11 drive
and lowest source interval, the separate eight-point terms are
+69,705.246 and −69,511.000 V. Integrating their **nodal sum**
gives +194.245750 V. With 12 and 16 radial samples the sums are
+194.657054 and +194.657697 V; the distributed term changes by less
than 0.001 mV. Thus the 411 mV change survives cancellation *before*
the field integral. It is a radial interpolation error of the mapped
FAC on this interval, not loss of precision from subtracting the
reported family voltages. None of these interval values is the net
loop voltage. The magnetic solve already uses difference coordinates;
this check changes neither its equations nor the solved currents.
At 24 radial samples the combined term is +194.657693 V, only
0.0043 mV from the 16-sample value. The two angular rules agree
within 0.00002 mV throughout.
:download:`Paired source measurement, both angular rules
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-C11-matched-closed-FAC-work-20261126.npz>`.

**Independent held-out results.** Apply the signed correction through
degree 208 and the periodic cap integration to *both* field components.
Keep the magnetic field trial fixed and re-solve as the FAC trial
grows. The maximum over all 81 normalized drives decreases on each
of the four held-out 250 km circuits:

.. csv-table::
   :header: "250 km circuit", "FAC 64 (mV)", "FAC 72 (mV)", "FAC 80 (mV)"

   4,131.11,72.69,7.65
   10,125.57,11.83,3.98
   11,115.88,45.54,20.92
   16 (reserved),32.95,15.26,8.31

The separately reserved 500 km circuit 18 stays near 1.51 mV.
On circuit 11's final worst drive, 11.36 mV is already present in
the solved field; the independent minus solved differences are
+6.56 mV poloidal and +3.00 mV toroidal. Its remaining error is
not solely an angular observation effect. Repeating the full cap work
at 64 by 385 and 80 by 513 samples changes the five total voltage
operators by less than 0.000012 mV. This bounds the difference
between those two integrations, not the uncertainty of every current
family or of the harmonic tail. No held-out measurement was enforced
as a current equation.
:download:`Signed source-corrected operators and drive budgets
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-ring-spectral-source-budget-4_10_11_16_18-20261126.npz>`.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/bisected-apex-current-versus-observer-refinement-20261126.png
   :alt: Four 250 km circuit residuals decrease when FAC order increases. At fixed currents the 100 km toroidal field discrepancy also falls at four radii when its geographic observation degree increases, but not monotonically.

   Left: the independently integrated *total* loop voltage; the
   solution changes with FAC order. Right: a *shell density*, on
   one unchanged drive, compared with the unfiltered joined field.
   Neither harmonic degree nor a single shell is an integrated error.

Does this require rebuilding the *solved* poloidal field? Replaying
the local-cap mutual work on its actual degree-96, 14-panel radial
trial and all 204 original source radii changes the three circuit
operators by at most 0.0028, 0.139 and 0.0011 mV respectively on the
finest rates. The original and replayed narrow-circuit local-cap work
rows differ by :math:`1.8\times10^{-8}` in relative norm. The
original toroidal assembly already used exact longitudinal footprint
moments. This limits the impact of this specific source issue on
these solved observables; it is not a general energy or field bound.
:download:`Original and independently re-integrated native poloidal work
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-native-P96-local-cap-replay-20261126.npz>`.

There is also a **radial** poloidal test independent of this cap
replacement. At fixed degree 96, apply the same physical source
integral either to the original 14-panel radial trial or to the
analytic Dirichlet Green solution. At eight samples per source
interval their difference on the finest rates has operator norm
5.93, 26.06 and 1.33 mV on circuits 0, 3 and 7. Replacing the native
source integration while keeping the radial trial unchanged gives
53.08, 60.93 and 93.97 mV at that rule. These norms do not add; this
is not a converged radial error estimate. All 34 source intervals are
retained so the result can be compared on the same signed drives at
finer source quadrature. The older independent Green and 14-panel
results replay on the older rates within 0.00004 mV after mapping the
shared current coordinates. :download:`Eight-point same-source
radial work comparison
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-matched-P96-projected-source-q8-20261126.npz>`.

With **twelve** samples on each of the same 34 source intervals,
substituting the independent currents into the original radial trial
changes its circuit operators by only **0.08, 0.23 and 0.37 mV**.
The apparent 53--94 mV source disagreement above was in the
independent eight-point integral. On the twelve-point sources the
analytic Green field still differs from the 14-panel radial field by
**5.90, 26.06 and 1.33 mV**. For circuit 3 the change of this
Green-minus-spline operator between source rules is 0.020 mV.
Thus its magnitude is not explained by the identified source
integration error. Refine the *field* panels at fixed source and
degree before re-solving; these are not additive bounds on the
degree-208 total voltage.
:download:`Twelve-point source and radial-field comparison
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-matched-P96-projected-source-q12-20261126.npz>`.

On circuit 3's 26.06 mV worst drive, sum the *signed* work of
all physical currents within each radial interval. The first
96 km (interval 1) contributes −0.91 mV; the first three intervals
together contribute +0.22 mV. The first fourteen, reaching about
1,677 km above the ionosphere, contribute +25.32 mV. The mismatch
is not a thin layer at the lower boundary. Some raw coordinate
families contribute more than 13 V with opposite signs: attributing
the discrepancy to either voltage independently would be misleading.
Rearranging the sum into the 15 physical current differences and
the remaining currents recovers the signed total within
0.000000001 mV. This last figure is a contraction check, not an
error bound on the physical integral.

**What limits the narrow circuit after extending the observer?**
On the original matched rates, every contributing toroidal shell
(299 in total) was remeasured. Keep the poloidal observer at 208.
At toroidal cutoffs 208, 256, 320 and 384 the order-80 maximum over
81 drives is **99.58, 60.77, 38.46 and 40.09 mV**. On the *same*
drive that maximized the 208 result it is **99.58, 45.45, 11.69
and 11.49 mV**. The independently repeated 176–208 band differs by
0.0592 mV in operator norm. The final 320-to-384 operator step is
7.71 mV, so a small step on the original drive is not evidence
of uniform convergence. These upper-degree measurements were made
on the original rates, not transferred to the enriched solution.

On the new maximizing drive at degree 384, 40.09 = **10.99 native
+ 27.92 poloidal reconstruction difference + 1.18 toroidal
reconstruction difference**, in mV. The absolute inner product of
the two normalized maximizing drives is only 0.287. Of that 27.92 mV,
14.95 mV is present when comparing the analytic radial Green and
14-panel spline fields *at degree 96*; 0.084 mV separates that
independent spline calculation from the solved poloidal field.
The remaining 12.89 mV includes changing geographic bandwidth and
source quadrature, and is not a pure radial error.
:download:`Complete signed toroidal spectrum on the original rates
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-T-highbands-C3-common-q8-20261126.npz>`.

**Isolate the radial representation on the enriched rates.** At fixed
degree 96, identical physical source columns, 12-point source rule and
perimeters, change **only** the radial magnetic field from 14 to 28
panels. On circuits 0, 3 and 7 the discrepancy from the analytic
Dirichlet Green integral changes from **5.907, 26.059, 1.330 mV**
to **0.059, 0.408, 0.111 mV**. These are operator norms over the
81 drives. The analytic Green work columns agree between the two
measurements. This tests a field representation on the actual source;
it is **not** a re-solve in the finer poloidal field.

To put the missing field into *all* self and mutual terms without
subtracting nearly equal energies, let :math:`J` embed the old
coefficients by exact spline knot insertion, and :math:`K=LL^T`
be the fine positive Dirichlet stiffness at a given degree. Take
the orthogonal complement :math:`Q_\perp` of the columns of
:math:`L^TJ`; :math:`\Phi=L^{-T}Q_\perp` has unit field energy
and zero overlap with the old space. The fine inverse is the old
inverse lifted by :math:`J`, plus :math:`\Phi\Phi^T`.
On **every** degree from 1 to 96 and all 408 independent radial
source nodes the relative error in the *missing field* is below
:math:`5.7\times10^{-14}`. For physical currents the radial loads
must be **summed over radius before forming their Gram**; otherwise
mutual energy between currents on distinct shells is lost. This
identity requires the same sources and integration in the old and
new spaces. Replay the old field separately before changing the solve.

As a physical assembly control, take geographic degree 96, orders 0
and 1 (both real phases), and the first two of 34 radial source
intervals. The adjoint assembly retains the work on **all 5,845
current columns**, including the 15 physical differences. Independently
expand three fixed mixtures of the mapped bulk and sheet currents
in the forward direction and solve their two radial Dirichlet
problems directly. The signed extra self/mutual work matrices agree
to **1.1 × 10⁻¹⁴** relative in spectral norm. In this control,
adding the two *energies* instead of their *loads* would change
the answer by **38.1%** in that norm. This is a sector test of
the implementation, not a complete poloidal energy assembly.
:download:`Current work from the first interval
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-P28-current-L96-m1-interval00-20261126.npz>`;
:download:`second interval
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-P28-current-L96-m1-interval01-20261126.npz>`;
:download:`independent two-interval magnetic work for the three source mixtures
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-P28-current-L96-m1-two-interval-check-20261126.npz>`.

The same independent check over **all 34 source intervals** gives
a relative error of **1.24 × 10⁻¹⁴** in the added work. Omitting the
mutual between the ten radial packets would change it by **44.4%**.
The result covers this sector, not the other geographic harmonics.
:download:`Complete-radius degree-96 sector check
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-P28-current-L96-m1-full-radius-check-20261126.npz>`.

For the full spectrum the forward calculation sums the physical FACs
and sheet currents on their traced lines *before* projection. Each
current mixture then gives all 9,408 real geographic harmonics through
degree 96. An independent calculation synthesizes the test field
first, integrates its work on each current, then applies the rates.
At :math:`r=1.32008`, pair both calculations with four disjoint
geographic bands. The relative discrepancies in the signed pairings
are :math:`4.4\times10^{-15}` for a random all-current mixture and
at most :math:`1.3\times10^{-9}` for three actual switch responses.
This is source adjunction, not a test of the boundary law.
:download:`Forward and adjoint all-degree source check
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-P28-source-spectrum-r204-20261126.npz>`.

.. _igrf-radial-green-work:

**A radial field mesh is not required to measure these currents.**
For degree :math:`\ell`, put :math:`s=r^2B_r/[\ell(\ell+1)]` and
:math:`f=-rj_{\rm DF}`. The homogeneous Dirichlet Green function for
:math:`-s''+\ell(\ell+1)s/r^2=f` is a product of an inner and an outer
solution on either side of its source radius. Integrate each side
separately; sum sources across every radial interval. This also gives
:math:`s'` directly, without differentiating sampled field values.
The angular field is still restricted to degree 96; the radial
current is still interpolated from 12 samples per physical interval.

On all 408 source nodes for the three fixed switch responses, compare
the work against the currents with the direct volume integral of
:math:`B_r` and :math:`B_{\rm CF}=s'/r`, including their signed mutual
work between responses. The two poloidal magnetic work matrices agree
to **2.3 × 10⁻¹⁵** relative. Manufactured Dirichlet fields also check
both :math:`s` and :math:`s'` independently. Reintegrating the
14-panel work agrees with the archived switch form to **1.1 × 10⁻⁷**
relative in spectral norm. Nevertheless, on each of the three drives
the 14-panel field misses **0.260%, 0.324%, 0.359%** of the analytic
poloidal work. The 28-panel field misses **0.092%, 0.127%, 0.144%**.
Integrating the squared field error in the volume reproduces the
Galerkin work deficit to better than :math:`3\times10^{-13}` relative.
The signed poloidal voltages through degree 96 on circuits 0, 3 and 7
replay the independent source-row observations within **0.04 µV**.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/bisected-apex-radial-field-error-20261126.png
   :alt: Most of the remaining 28-panel squared field error is in the lowest 96 km; high-degree errors fall strongly on refinement.

   Sum of the squared poloidal field errors of the three stated drives,
   not a worst-case error over all 81. At 28 panels **65.2% of the
   remaining error is within 96 km above the sheet**. This localizes
   a field approximation error, not a discontinuity in the physical
   electric field. The rates in this figure are held fixed. Magnetic
   work on a rate is not a time-dependent energy balance.

:download:`All-degree poloidal work and signed perimeter replay
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-P28-all-degree-switch-energy-20261126.npz>`;
:download:`direct Green source work and interval-resolved volume field
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-direct-radial-Green-fields-20261126.npz>`.

**Source or field in the lower layer?** Reintegrate the physical current
in the lowest interval using 12, 20 and 32 Gauss nodes. All other
currents, source intervals, geographic harmonics, perimeters and drives
are unchanged. Use the analytic radial field throughout. The 12→20
step changes the volume-field norm by **0.89–1.33%** of the old field;
the 20→32 step changes it by only **0.0021–0.0032%**. The largest
signed-voltage changes in magnitude on the three circuits and drives
are **0.0529 mV** and **0.000031 mV**, respectively. In contrast,
the 14→28 field change on circuit 3 is **+5.53, +1.77, −8.91 mV** on
those drives. The lowest source interval is worth refining for the
field itself, but its quadrature did not explain that voltage change.
This test does not assert source convergence in the other intervals
or on all 81 drives.

The coarse and added fields have also been applied independently to
**all 5,845 current equations**, including the signed differences.
Normalize each work row by the square root of its native poloidal
self-work; compare the Euclidean norm with the correspondingly
normalized native work on the same drive. Reintegrating the old
field gives **0.00061–0.00106%**; adding the radial fields gives
**0.61–0.85%**. Contracting these complete rows with the three rates
recovers the two independently computed work matrices to better
than :math:`9.1\times10^{-12}` relative. This measures the physical
equation change *before* allowing the currents to respond.
:download:`Independent lower-interval source refinement
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-direct-Green-lowest-source-refinement-20261126.npz>`;
:download:`complete signed current-equation comparison
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-P28-all-degree-current-work-comparison-20261126.npz>`.

**Allow the currents to respond; keep the measurements independent.**
Use the old magnetic solve as a preconditioner for the complete
28-panel current-equation change. This supplies three signed current
directions, not three fit parameters for circuit voltages. Compute the
analytic poloidal field of both the original rates and these directions;
apply the unchanged toroidal work and upper drive. Include all self
and mutual terms. The poloidal source-work and independent volume-field
matrices agree to :math:`9.5\times10^{-16}` relative. The three rate
corrections have magnetic norms **0.118–0.136%** of their respective
baseline rates. This is one correction in a three-dimensional space,
not the solution of all 5,845 new equations on all 81 drives.

On the held-out **100 km** circuit, both magnetic components measured
through geographic degree 208 give the following signed voltages in mV.
The target is zero; each column holds the imposed drive fixed. These
are the three archived diagnostic drives selected on circuits 4, 10
and 11, in that order; they are neither newly fitted nor a worst case
over all 81 boundary drives.

.. csv-table::
   :header: "Rates", "Drive 1", "Drive 2", "Drive 3"

   Original,13.767,1.792,−20.544
   One magnetic-work correction,8.534,1.859,−13.615

This is not uniform improvement. On held-out 250 km circuit 11, for
example, drive 2 goes from **5.20 to 6.73 mV**. The narrow circuit
also remains sensitive to the *measurement*: on candidate drive 3,
adding degrees 177–208 changes the toroidal part by **−45.12 mV**
and the poloidal part by **+0.25 mV**. Changing eight to twelve support
samples moves the degree-208 candidate voltage on this circuit by at
most **0.32 mV** across the three drives. Neither changing a radial mesh
nor stopping once one voltage has become small answers this test.

The same candidate rates also give a separate Ampère check. On the
96 finest contours compare magnetic circulation with the independently
enclosed volume FAC **plus** separating-sheet current. For each region
and drive normalize its maximum absolute defect by the largest absolute
enclosed current in that region on that drive. In wholly closed patches
the maximum over the three drives falls from **7.36% to 2.20% to 1.31%**
at 96, 112 and 128 meridional panels with longitude order 88. Raising
longitude order to 96 at 128 panels gives **1.34%**, not another
decrease. At that resolution the cap and crossing-region values are
both below **0.01%** on these drives. This measures the reconstructed
field; it does not validate a time history. In fact the toroidal field
used by the solve (48 meridional panels, order 80 plus the five compact
fields through order 140) gives closed-region errors of **19.78%,
17.34%, 23.21%** on these exact same candidate rates. A converged
poloidal solve could not make that toroidal reconstruction accurate
for these currents. Circulation and magnetic work in a finer field
are separate tests.
:download:`Magnetic search fields and fixed-drive step
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-corrected-current-rates-20261126.npz>`;
:download:`held-out signed voltages and finite-area current checks
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-corrected-physical-circuits-20261126.npz>`.
:download:`Actual and refined toroidal fields against the same enclosed currents
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-first-native-and-refined-currents-20261126.npz>`.

**Do the equations away from the three test directions improve?**
Compute :math:`r=(T+P_{\rm Green})\dot j+f_{\rm upper}` by applying
the volume field to every one of the 5,845 current tests. Use the actual
upper force, not its replacement by work on a saved approximate switch
rate. Normalize by :math:`\|r\|_{H_0^{-1}}/\|f_{\rm upper}\|_{H_0^{-1}}`,
where :math:`H_0` is the original magnetic matrix used to precondition
the corrections. On drives 1, 2 and 3 respectively, this changes from
**0.2541%, 0.2697%, 0.2185%** to **0.1969%, 0.2202%, 0.1682%**.
The six-by-six signed current-work matrix recovered from the complete
equations agrees with the independent volume-field integral to
:math:`1.1\times10^{-11}` relative. Re-equilibrating just the first three
directions from those rows reduces their own residual to roundoff,
but moves the three degree-96-poloidal/native-toroidal loop readings
by no more than **0.0053 mV**. The next current directions must test
the remaining physical equations; refining the same three coefficients
cannot settle the Faraday check.
:download:`Complete current-equation residuals on the two sets of rates
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-corrected-all-current-residual-20261126.npz>`.

**Does the seemingly small narrow-loop voltage survive an independent
angular refinement?** On all 299 contributing shells, integrate the
additional toroidal harmonics against *each physical current*, keeping
the poloidal measurement at degree 208 and the radial support rule at
eight. Repeating the last overlapping toroidal band changes the
candidate voltages by at most **0.052 mV** on the three drives; do not
add that band twice. At toroidal degree 384 the three candidate
voltages are **+5.802, −16.597, +0.036 mV**. Their changes from degree
320 are **−0.538, −0.826, +1.587 mV**: the last voltage is much smaller
than its own last refinement step. On the *baseline* rates the maximum
over all 81 unit drives at degrees 208, 256, 320, 384 is **99.58,
60.75, 38.43, 40.06 mV** for this observer. There is no corresponding
81-drive claim for the three-column Green correction.

The three imposed unit drives are correlated. To compare *all* unit
combinations within the measured three-dimensional space, factor their
columns in the surface-RMS metric by QR and evaluate the voltage row
on the orthonormal columns. At degree 208 this maximum improves from
**27.28 to 18.26 mV**, but at 384 it **increases from 16.58 to
20.11 mV**. Thus the near-zero third reading does not even establish
uniform improvement *within* the tested space. As a check, projecting
the independent full 81-drive baseline operator into the same space
recovers its restricted maxima within **0.08 µV**.
:download:`All-drive baseline and restricted-drive comparisons
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-corrected-C3-drive-subspace-20261126.npz>`.

**Does solving additional current equations fix the 100 km test?**
Re-equilibrate the first three directions using the measured residual.
Apply the old magnetic inverse to the remaining residual and remove
the directions already solved, using their magnetic inner product.
This supplies three more current directions. Reintegrate their actual
mapped FAC and sheet sources on all 34 intervals. The poloidal
source-work and volume-field matrices of the new directions agree to
:math:`6.6\times10^{-15}` relative. Independently pairing the new
currents with the previous field and upper drive reproduces their
three-by-three forcing to **0.00393%** relative. Neither this check
nor the direction selection uses a held-out circuit.

.. csv-table::
   :header: "Toroidal observer degree", "Original", "First correction", "Second correction"

   208, 27.28, 18.26, 10.08
   256, 25.45, 18.06, 12.70
   320, 15.71, 18.20, 23.13
   384, 16.58, 20.11, 25.44

Entries are maximum absolute mV for a unit surface-RMS drive in the
**same three-dimensional span**; they are not maxima over all 81
drives. The poloidal observer remains at degree 208. The maximizing
direction can change between entries. At toroidal degree 384 the
second rates give **+0.717, −16.061, +6.787 mV** on the three
original fixed drives. Thus an apparent improvement identified at 208
does not survive changing only the toroidal measurement. On those
same rates the closed-patch Ampère errors of the actual field are
**17.54%, 16.28%, 22.34%**, compared with **0.70%, 0.48%, 1.18%**
on the independent 128-panel, order-96 field.
Independently applying all **5,845** current equations to the second
rates gives **0.03904%, 0.05278%, 0.03588%** in the unchanged
inverse-energy residual norm. The signed work recovered from the
individual equations agrees with the independent volume work of the
three new fields within :math:`9.3\times10^{-13}` relative. Improving
those weak equations did not improve the finest measured voltage.
:download:`Second magnetic correction with its independent mutual-work check
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-second-current-rates-20261126.npz>`;
:download:`same 299-shell, fixed-drive and restricted-drive Faraday measurements
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-second-C3-drive-subspace-20261126.npz>`;
:download:`actual and independently reconstructed currents on the second rates
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-second-native-and-refined-currents-20261126.npz>`.
:download:`Second correction tested against every current equation
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-second-all-current-residual-20261126.npz>`.

**Where does the 25.44 mV come from?** Keep the circuit and currents
fixed. Measure the voltage of the actual field first: poloidal degree
96 with the solve's 20-point lowest source interval, and the full
toroidal field including the compact FAC fields. Then replace the
poloidal and toroidal measurements separately. Reconstructing the
first rates this way replays their independently integrated forward
perimeter within **0.006 µV**. On the second rates the lower-source
change from 12 to 20 points is at most **0.029 mV** across the three
original drives.

.. csv-table::
   :header: "Toroidal cutoff", "Solved P + T", "Observed P − solved P", "Observed T − solved T", "Total (mV)"

   208, −18.177, −2.720, +30.974, +10.076
   320, +17.902, +5.024, +0.209, +23.135
   384, +18.058, +4.893, +2.488, +25.439

Within each row, all three signed terms use the drive maximizing
**that row's total**, in the same three-dimensional span. It is not
generally the same drive between rows. At 208 opposite signs hide a
large toroidal observation change. At 384 most of the residual is
already in the physical footprint tested on the solved field. This
rules out an observer-only explanation. It does not separate an
incompletely solved current system from a closed test current that
its finite trial cannot represent. That distinction requires the
residual weighted by the magnetic projection of the held-out test,
not another angular cutoff.
:download:`Signed voltage attribution, first correction
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-first-same-drive-voltage-budget-20261126.npz>`;
:download:`signed voltage attribution, second correction
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-second-same-drive-voltage-budget-20261126.npz>`.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-C3-signed-convergence-20261126.png
   :alt: At degree 208 the measured maximum decreases with both corrections; at 384 it increases. The finer signed voltage is dominated by the solved field.

   The left panel holds the three-dimensional drive space fixed, not
   a single maximizing direction. In the right panel, bars of one
   color are on one and the same physical drive and add to its total.
   The independent poloidal observer stays at degree 208 in both.

**Can an unfinished solve explain the solved-field part?** Let
:math:`H=T+P` be the finite magnetic operator and :math:`h` the
held-out circuit's physical flux row. Its poloidal part, computed
against every current with the mixed 20/12-point source rule, replays
the direct forward perimeter within **0.015 µV** on the second rates.
It enters the diagnostic, never the evolution equations. For any test
projection :math:`z`, the residuals :math:`r=Hx+f` and
:math:`d=h-Hz` give the exact finite-system identity

.. math::

   h^T(x-x_*)=z^T r+d^T H^{-1}r,\qquad Hx_*=-f .

The toroidal Gram :math:`T` factors without a shift, and the
poloidal volume-field Gram is positive semidefinite. Consequently
:math:`0\preceq H^{-1}\preceq T^{-1}`. The remainder differs from
:math:`d^T T^{-1}r/2` by at most
:math:`\|d\|_{T^{-1}}\|r\|_{T^{-1}}/2`.
This bounds the impact of unfinished *iteration in this model*,
not discretization or uncertainty in the measured work. With no
adjoint, the degree-384 drive gives an interval **−4.363 to
+4.401 V** for the fully solved native voltage: far too wide to
decide a millivolt question. Using the original inverse for :math:`z`
gives :math:`z^T r` equivalent to **+0.017 mV**, but that is an
estimate, not a bound. Reconstructing its Green field on all 416
source nodes and testing it on all 5,845 equations narrows the
interval to **−26.08 to +62.32 mV**. Its source work and independent
volume Gram agree within :math:`1.3\times10^{-12}` relative.
At that stage zero was **not excluded**.
:download:`First independently evaluated finite-solve enclosure
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-C3-adjoint-voltage-bound-20261126.npz>`.

Apply the same approximate inverse once to the *measured adjoint
defect*. Independently reconstruct this incremental field and test
it on every current equation. This changes the error enclosure,
not the primal rates. With the same fixed drive the new interval
is **+4.091 to +31.924 mV**. Thus unfinished iteration alone cannot
explain the failure of this finite system's 100 km circuit.
The independently integrated volume and source work of the
increment agree to :math:`7.8\times10^{-14}` relative.
Reversing the factorization order changes any new endpoint by less
than **0.00008 mV**. On the drives maximizing the separate 208,
256 and 320 measurements the corresponding native voltage bounds
are **[−31.30, −5.61]**, **[−8.56, +9.33]** and **[+3.91,
+31.75] mV**. They refer to different drives, not a trend with
resolution on a single drive. None is an enclosure of the
continuum solution or of spatial quadrature error.
:download:`Incremental adjoint, all-current enclosure and factor-order replay
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-C3-adjoint-increment-voltage-bound-20261126.npz>`.

Numerically, the equilibrated toroidal Gram alone has an estimated
reciprocal one-norm condition number of :math:`8.2\times10^{-16}`.
This is not the condition number of :math:`H`. On the footprint row,
the three drive residuals and their degree-384 combination, the
inverse norms change by at most **0.0015%** between lower-triangle,
upper-triangle and reversed symmetric factorizations. That check
was repeated on the measured adjoint defect: reversing the current
order changes the degree-384 interval's endpoints by less than
**0.00025 mV**. This tests numerical reproducibility without adding
resistance or changing the field equations.

There is also a comparison which does *not* change the maximizing
drive between iterations. Fix the second rates' degree-384 drive.
Contract the exact same held-out work row with the original, first
and second rates: **+5.221, +12.122, +18.058 mV**. The solved-field
regression on that drive is real, not a change in which drive is
worst. Subtracting the old-inverse estimate of the outstanding
iteration error gives **19.453, 18.827, 18.041 mV** respectively.
Their proximity is a reason to test for a finite-space residual,
not three independent confirmations of one.
:download:`Physical footprint work on all the current tests
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-second-held-out-test-work-20261126.npz>`.

**Which part of the 100 km footprint do the smooth current tests see?**
An independent control is available before interpreting that question.
Circuit 0 is the first explicitly represented, 250 km compact FAC
pair. On the original and first corrected rates, its forward curved
perimeter agrees with its separately integrated current equation to
within **1.3 µV** on the three drives. Its toroidal and poloidal
voltages are several volts with opposite signs. This checks incidence,
sign and units for a represented source, not held-out convergence.

For circuit 3 write its signed FAC per traced apex radius and longitude
as :math:`A(u)[G(v-v_1)-G(v-v_2)]`. Project the periodic factor using
its exact Fourier moments. Project the unit lobe :math:`A` onto
:math:`w+\sum_i a_i(U_i-w)`, which keeps its integral exactly one.
Neither projection sees the magnetic field or the voltage. Applying
these tests to the second rates gives zero imposed upper work for
every one of the 81 drive columns. At the switch the lower
normal-rate increment is also zero: changing the return arc on that
sphere cannot supply an extra Faraday voltage.

At the actual 24 apex cells and longitude order 80 the smooth
projection's relative density errors (in :math:`du\,dv`) are
**5.45% in apex radius, 61.94% in longitude, and 62.09% jointly**.
The same joint measure is **1.35%** for held-out 500 km circuit 7.
This measures the smooth tensor subspace, not a best fit in the full
space, which also contains localized currents. Nor is it a voltage
error. In particular, halving the apex cells' widths once more only
changes circuit 3's density error from 62.09% to 61.95% at order 80.

Hold fixed the second rates and their degree-384 maximum drive:

.. csv-table:: Signed native magnetic voltages (mV)
   :header: "Test source", "Poloidal", "Toroidal", "Total"

   Physical 100 km footprint, +3285.918, −3267.860, +18.058
   Smooth projected footprint (24 cells; order 80), +3315.689, −3315.421, +0.268
   Physical minus projected, −29.771, +47.561, +17.790

On this particular drive, increasing the smooth test's longitude
order from 64 to 80 changes its total from **+0.263 to +0.268 mV**.
The two magnetic terms change far more than their sum. The difference
of **+17.790 mV** is a measured work difference on fixed numerical
rates, not a proof that modes above 80 cause it: the radial test and
the way the field is paired with it also differ. The projection neither
replaces the held-out circuit nor changes the solve.
:download:`Physical and projected tests, individual drive columns and source refinements
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-closed-source-projection-components-20261126.npz>`.

The poloidal difference can be separated one coordinate at a time.
Keep the rates, geographic field degree (96), toroidal maximum drive
and physical apex lobe fixed. On both traced legs synthesize the
Green field on each of its 416 source nodes. Integrate directly over
the two compact longitude lobes; independently Fourier-transform
the field in *apex longitude* and pair it with the exact lobe moments.
On this drive the **−29.771 mV** difference is:

* **−28.455 mV** on replacing the projected apex lobe by its physical
  shape while retaining longitude orders through 80;
* **−1.317 mV** on restoring the full physical longitude shape;
* **+0.00068 mV** between that direct source pairing and the
  independently measured curved perimeter.

Increasing the support quadrature from 8 to 16 points changes the
full poloidal voltage by **0.041 mV**; doubling the longitude grid
from 384 to 768 changes the retained band voltages by less than
**0.000001 mV**. These are measured changes, not rigorous bounds.
The large longitude *density* error therefore does not identify the
dominant poloidal *work* error. This split changes the test, not the
current rates, and it cannot be transferred to the toroidal component.
:download:`Node-by-node poloidal voltage, nested longitude cutoffs and direct support control
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-C3-poloidal-apex-Fourier-20261126.npz>`.

The native toroidal scalar trial contains apex-longitude orders
through 80. Only its five energy-orthonormal compact-current fields
can contribute higher orders. If :math:`F` contains these fields,
:math:`B` their compact source loads and :math:`G_0,G_1` the nested
shell Poisson inverses, Galerkin orthogonality gives
:math:`(G_1-G_0)B=F(F^TB)`. The saved compact self and mutual work
therefore recover the *already solved* response using one linear
combination of the compact sources. Pair each longitude mode of that
field with the physical footprint. Summing the modes reproduces the
archived enrichment on all 191 shells (maximum error below **1 nV**).
The entire signed toroidal contribution above order 80 is just
**+0.00235 mV** on this earlier rate and drive. This is not a general
property of that cutoff (see :ref:`igrf-narrow-footprint-work` for the
193- and 202-pattern rates). The much larger differences at high
*geographic observer degree* concern another representation.

.. csv-table:: Change of test on fixed rates (signed mV)
   :header: "What changes", "Poloidal", "Toroidal", "Total"

   Smooth represented test, +3315.689, −3315.421, +0.268
   Restore the physical apex-radius lobe at fixed order 80, −28.455, +47.559, +19.104
   Restore longitude orders above 80, −1.317, +0.002, −1.314
   Direct poloidal source to curved-perimeter check, +0.00068, 0, +0.00068
   Physical footprint, +3285.918, −3267.860, +18.058

There is an independent check on attributing this to the apex
profile. Synthesize the poloidal field against the 12-, 24- and
48-cell smooth lobes with the *same* order-80 longitude test and
quadrature. Their voltages minus the physical-lobe value are
**−397.33, +28.46 and −0.96 mV**, respectively. At both previously
assembled resolutions, these direct physical integrals reproduce
the work of the represented current within **0.01 µV**. This is
convergence of a measured poloidal functional at fixed rates,
**not** three coupled re-solves or a bound on their errors. The
above discrimination concerns one drive on one 100 km circuit.
:download:`Signed source-shape budget and toroidal shell replay
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-C3-source-shape-budget-20261126.npz>`.

The same comparison is now available for **both** magnetic
components. Neither the 100 km circuit nor any other footprint was
used to select the new currents. Bisect all 24 apex cells, retain
longitude order 80, and measure the old field on the 3,864
additional, charge-balanced smooth currents. Restriction back to
the 3,541 existing smooth tests reproduces their independently
assembled work within :math:`3.1\times10^{-9}` (poloidal) and
:math:`2.6\times10^{-8}` (toroidal), relative norm on each drive.

.. csv-table:: Test on fixed rates and the same fixed drive (signed mV)
   :header: "Apex test for circuit 3", "Poloidal", "Toroidal", "Total"

   12 cells, +2889.901, −2882.516, +7.385
   24 cells, +3315.689, −3315.421, +0.268
   48 cells, +3286.276, −3267.217, +19.058
   Physical lobe at longitude order 80, +3287.234, −3267.862, +19.371

The 48-cell projection differs from the physical apex test by
**−0.313 mV** in total on this drive. The old projected voltage
near zero was not evidence of convergence of the physical 100 km
loop. It was largely cancellation in a test that poorly measured
the actual field. For the 500 km circuit 7, the 24- and 48-cell
smooth test voltages are **−0.006 and +0.062 mV** on the *same*
drive. A complete finer-space solve and an independently converged
field observation are distinct from these fixed-rate tests.
:download:`Three circuits, both components, individual physical drives
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-coarse-fine-held-out-test-voltage-20261126.npz>`.

**First actual finer-current step: reject this restricted solve.**
Use the residual on all 3,864 additional tests to choose one
signed fine current per independent drive. Its density Gram
:math:`\int D_i D_j\,du\,dv` sets a search direction only.
Solve amplitudes in magnetic work, without regularization. Include
the poloidal Green energy and the native toroidal work with its
compact-field additions. The poloidal volume and source Grams
agree within :math:`1.7\times10^{-15}` relative. Testing the fine
sources on the old poloidal field reproduces the reverse pairing
within :math:`1.4\times10^{-15}` relative. All upper drives and
the lower boundary law are unchanged.

.. csv-table:: Same fixed degree-384 drive, signed voltages in mV
   :header: "Degrees of freedom allowed to respond", "250 km control (native)", "100 km held out (native)", "100 km independent P208/T384", "500 km held out (native)"

   Original rates, −0.148, +18.058, +25.439, +0.134
   Re-equilibrate only three original response patterns, −0.148, +18.058, +25.439, +0.134
   Re-equilibrate those three plus three finer FAC directions, +101.018, +1119.197, +1126.391, +204.891

The normalized six-coordinate magnetic Gram is positive definite
(condition number 176); its restricted residual falls by a factor
of more than :math:`10^9`. That is **not** convergence of the old
5,845 equations or of the enlarged current space. In particular,
the control is itself one of the old current equations with zero
imposed work. Its failure shows that permitting only the three
old *response patterns* to change did not preserve the other old
equations. The high-degree measurement reconstructs the field from
the curved FAC source and radial crossings on 299 physical spheres,
not from a row of the six-coordinate Gram. The source exposure at
48 cells remains informative; this failed re-solve is not evidence
that a fully equilibrated 48-cell discretization is worse, or that
the continuum boundary law is inconsistent.
:download:`Restricted magnetic solve, components, reciprocity and native perimeters
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-fine-current-span-switch-20261126.npz>`;
:download:`Independent geographic Faraday, signed fixed drives and span maxima
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-fine-directions-C3-geographic-equilibrated-comparison-20261126.npz>`.

Independently integrate the mutual work of each new FAC against
all 5,845 old FAC and sheet equations, using the same physical
field. The reverse pairing with the three original responses
agrees to :math:`9.0\times10^{-10}` (poloidal) and
:math:`1.2\times10^{-9}` (toroidal) in relative norm. On the
fixed drive, the 250 km control's **current equation** now reads
**101.016 mV**, compared with **101.018 mV** on its curved
perimeter. Thus its regression really is a violated old equation,
not a disagreement in how the two observers follow the loop.
The ordinary norms of the original residual vectors increased by
about two orders of magnitude on the three imposed drives; this
coordinate-dependent norm is not a physical voltage.
:download:`All old/new mutuals, signs, and represented control
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-old-current-response-to-finer-FACs-20261126.npz>`.

Hold the rejected finer-current amplitudes fixed and ask what would
happen if the old currents were **fully equilibrated**. The effective
old drive includes the mutual work of the fixed finer currents.
The old footprint adjoint and its independently measured defect
therefore apply without a new field approximation. On the fixed
degree-384 drive the old residual's adjoint-weighted contribution is
**+1.10505 V** of the observed **+1.11920 V**. The finite-system
energy inequality above encloses the conditional equilibrium voltage
in **[−83.95, +112.25] mV** (endpoints rounded outwards, both
factorization orders). Hence the old imbalance accounts for at least
**1.007 V** of the excursion. This does *not* decide whether the
remaining voltage is zero, or what the new FAC amplitudes should be.

A different check follows the transported currents through finite
patches on three spheres. For the fixed drive, the peak closed-patch
Ampère discrepancy in the original and rejected fields is respectively
**20.28% and 19.67%** of the peak enclosed current in that region.
Keeping the currents fixed but independently refining the observing
field gives **0.278% and 0.266%**. Both reconstructions still reject
Faraday on the restricted rates. A good independent reconstruction
alone would not have removed the old work imbalance.
:download:`Traced finite-patch currents and circulations of the finer FACs
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-fine-FAC-native-and-refined-enclosures-20261126.npz>`.

.. _igrf-compensated-current-switch:

Allowing the original currents to respond to the finer FACs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use the original approximate inverse to obtain two sets of three
directions: the old currents' response to their outstanding equations
and their response to the measured old/new mutual work. All original
FACs and sheets can contribute to each direction. Keep these directions,
the original three responses, and the three finer FACs independently
adjustable. Form each compensated field from physical sources *before*
integrating; do not subtract large independent energies to infer a small
net one. The applied drive does not change. No perimeter measurement
sets an amplitude.

.. csv-table:: Signed mV on the unchanged degree-384 drive
   :header: "Adjustable currents", "250 km control, native", "100 km, native", "100 km, geographic P208/T384", "500 km, geographic P208/T208"

   Original rates, −0.148, +18.058, +25.439, +0.191
   Re-equilibrate the nine original-current directions alone, +0.125, +19.935, +27.178, +1.043
   Also equilibrate the three finer FACs, −36.428, +400.104, +408.485, +134.451
   Add the response to the complete original-current residual, +2.656, +88.147, +97.163, +12.078
   Resolve the upper-drive and finer-FAC responses separately, +0.962, +23.102, +32.158, +2.506
   Repeat the separate-load update on the new equilibrium, +0.422, +10.252, +19.327, +0.317

The directly integrated volume and source forms agree to better than
:math:`4\times10^{-14}` relative in each magnetic component.
Using the volume form instead to solve changes the measured voltages by
less than **0.000001 mV**. At fixed rates, changing the held-out
toroidal observer from 208 to 384 gives **377.73 → 408.49 mV**;
it does not cause the volt-scale regression or restore the zero target.
On the twelve-direction rates, the largest closed-patch Ampère discrepancy
is **39.52%** in the native solve field and **1.11%** in the
independently refined field, normalized to the same region and drive.
Neither the footprint nor the current checks pass. The trial is
rejected; this is not a 48-cell equilibrium or a trajectory.
:download:`Compensated magnetic solve, all cross terms and independent volume contraction
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-compensated-current-switch-20261126.npz>`;
:download:`Independent P/T and angular comparisons on the three circuits
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-compensated-independent-circuits-20261126.npz>`;
:download:`Mapped currents, separating-sheet currents and finite-patch Ampère on the same rates
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-compensated-independent-enclosures-20261126.npz>`.

The old footprint adjoint provides an attribution without fitting the
failed loop. Write :math:`B` for the old/new mutual work, :math:`y`
for the new FAC amplitudes, :math:`\Delta x` for the change in old
currents and :math:`d=h_o-H_o z` for the measured old adjoint defect.
The change in the native voltage is, in consistent work units,

.. math::

   \Delta V =
   z^T(H_o\Delta x+By)+d^T\Delta x+(h_y-B^Tz)^Ty .

On the fixed drive these three terms are **+397.256, +0.630 and
−15.840 mV**; their sum reproduces the measured **+382.046 mV**
increase. The first term tests a real change in the old equation
residual. This is an exact decomposition for this particular adjoint,
not a proof that the fully equilibrated voltage is the sum of the other
two terms.

How much of that error can survive equilibration? The total magnetic
work is :math:`H=T+P`. The poloidal Gram matrix :math:`G` of the
measured fields, and their work :math:`J` on *every* current test,
give :math:`T+JG^{-1}J^T\preceq H`: the omitted squared poloidal
field is nonnegative. This bounds a voltage using the measured primal
and adjoint defects. It changes neither the evolution nor the drive.

* With the finer amplitudes held at zero, the native 100 km voltage
  at equilibrium of the original 5,845 equations is in
  **[+13.48, +22.70] mV** on this drive. Solving those equations more
  accurately cannot repair that footprint.
* Free all three finer amplitudes as well. Testing only the original
  six directions encloses the same 5,848-equation equilibrium in
  **[−175.8, +187.1] mV**; the twelve measured fields narrow this to
  **[−56.8, +62.6] mV**. Thus at least **337 mV** of the +400.10 mV
  native trial error is unresolved current equilibrium. Zero remains
  possible, not demonstrated. The bounds enclose both orders of
  factorization. They concern the specified discretization and
  quadrature, not the continuum or the refined geographic observer.
* Changing only how we select amplitudes in the same twelve directions
  does not fix the problem. Minimizing the weighted residual over
  **all 5,848 equations** gives **+408.34 mV** on the independent
  circuit, against +408.49 mV from magnetic-work minimization.

The separate source-space test checks all **3,864** added FAC patterns,
not just the three directions used in the re-solve. The norm of their
unbalanced work, dual to squared current density in the traced chart,
retains **96.64%** of its original value on the fixed drive. Of its
remaining squared norm, **98.73%** lies at longitude orders 0–32,
well below the cutoff of 80. The three selected equations themselves
are nearly zero. These are statements about current-test work,
not percentages of the voltage. They locate missing *current
responses*, without implying that the physical model needs a different
boundary law or that resolving a metre-scale sheet would fix it.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-compensated-Faraday-attribution-20261126.png
   :alt: Independent 100 km errors are 25.4, 1126.4, 408.5 and 97.2 mV. The original-current imbalance contributes +397.26 and +85.06 mV to the change on the last two trials.

   The independent measurement rejects the trial. The signed balance
   explains why its large error is not the error of the converged
   finite equations.

:download:`All-current equations, signed attribution and finite-system voltage bounds
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-compensated-all-current-equations-20261126.npz>`;
:download:`All 3,864 finer FAC tests, with their apex and longitude-order contributions
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-compensated-all-apex-tests-20261126.npz>`;
:download:`Independent circuits after minimizing all equation residuals in the same span
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-minimum-residual-independent-circuits-20261126.npz>`.

**The correction in the last row is an out-of-sample test of this
diagnosis.** Apply the original inverse to the imbalance on every
original FAC and sheet, remove the already measured original-current
directions in magnetic energy, and integrate the three resulting
fields. Re-solve with all fifteen amplitudes free. The curvature,
boundary forcing, field resolution and observing circuits are unchanged.
On the 100 km circuit the original and finer current contributions to
the independent flux are **−4.852 and +4.949 V**. Their signed sum is
**+97.16 mV**. This is a genuine reduction from +408.49 mV, not a
pass. The geographic and native voltages differ by about **9 mV**;
the choice of observer does not explain the **311 mV** improvement.
The represented native 250 km control also returns near zero. The
same-rate closed-patch Ampère discrepancies, however, increase from
**39.52% to 42.35%** (native) and **1.11% to 1.17%** (refined field).
The new poloidal self-work agrees with the independent volume integral
to :math:`2.7\times10^{-15}` relative. This is instantaneous magnetic
work, not a time-dependent energy balance.

**Which load is responsible?** Linearity lets us answer without
changing the experiment. Write the original-current equation as
:math:`H_o x+f+By=0`, where :math:`f` is the prescribed drive
and :math:`y` contains the three finer FAC amplitudes. In the
same retained original-current space, solve separately for the
response :math:`x_f` to :math:`f` and the three columns of
:math:`X_B` responding to :math:`B`. Test their defects against
**all** original FACs and sheets:

.. math::

   r_o = (H_o x_f+f) + (H_o X_B+B)y .

On the fifteen-pattern rates those terms, tested with the same
footprint adjoint, are **+0.174 and +84.680 mV**. On the preceding
twelve-pattern rates they were **+1.871 and +395.178 mV**.
These numbers split the *absolute* old equation defect, not its
change from the original rates. The two contributions add back to
the independently tested defect. This identifies a specific missing
response: the field of a finer FAC requires a compensating change
throughout the original currents and sheets. Misrepresenting the
prescribed drive is not the main source of this circuit error.

Using the new measured fields for both orders of the finite-energy
bound gives **[−11.05, +17.38] mV** for the fully equilibrated native
100 km voltage. Compare this with **+88.15 mV** measured in the
native trial: more than **70 mV** is still unresolved current
equilibrium. The bound does not imply a nonzero physical voltage,
nor does it prove zero. The independently reconstructed 250 km control
equation and native perimeter give **+2.653 and +2.656 mV**.
:download:`Independent current equations, separated loads, adjoint replay and voltage bounds
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-global-residual-all-current-equations-20261126.npz>`.

The wider source check also improves, but not to zero. Testing all
3,864 omitted or partially represented FAC patterns against these
same fields gives **82.18%** of the original norm on the fixed drive
(twelve-pattern rates: 96.64%). On the three individually prescribed
drives the new ratios are 83.49%, 87.13% and 83.64%. On the fixed
drive **98.44%** of the remaining squared norm still lies at orders
0–32. The three chosen FAC equations have residuals of only
:math:`3.4\times10^{-10}` of their original joint norm. That small
number is not a substitute for the wider test.
:download:`All added FAC tests on the corrected rates, separated by apex cell and longitude order
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-global-residual-all-apex-tests-20261126.npz>`.

:download:`Rates, physical magnetic work and boundary work after the residual correction
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-global-residual-switch-20261126.npz>`;
:download:`Independent geographic circuit voltages on the corrected rates
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-global-residual-circuits-20261126.npz>`;
:download:`Currents and independent finite-patch Ampère checks on those same rates
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-global-residual-enclosures-20261126.npz>`.

**Separate the two loads before testing the shell field.** Six additional
original-current directions respond to the three upper drives and the
three fine FAC fields separately. All 21 directions are then free in
the same magnetic work solve. Neither the drive, current laws, magnetic
energy nor the test loops were changed to obtain the lower voltages in
the table. They are switch rates, not a steady or evolving trajectory.
:download:`21-pattern solve <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-separate-drive-and-FAC-switch-20261126.npz>`;
:download:`direct finite-footprint voltages <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-separate-drive-and-FAC-circuits-20261126.npz>`.

Testing all 5,845 original current equations and the three fine FAC
equations narrows the bound on the exact native 100 km voltage to
**[−1.05, +7.35] mV** on the preselected combination, versus the
trial's **+23.10 mV**. Its adjoint-weighted original-current defects
from the upper load and the finer FAC magnetic load are **−0.40 and
+20.35 mV**. Independently the 250 km represented test gives
**+0.959 mV** from its current equation and **+0.962 mV** from the
native perimeter. Do not extend that agreement to the 100 km circuit.

The three prescribed upper drives separately give bounds **[+7.13,
+21.06]**, **[−23.18, −8.32]**, and **[−24.99, −11.59] mV** at
the exact native equilibrium. Reversing the original-current
factorization order changes their endpoints by less than 0.000008 mV.
The fixed combination can cancel errors that are necessarily nonzero
on each individual drive. Thus the remaining error is not **only**
unfinished current iteration. The statement applies to the given
finite magnetic work and observation operators, not to Maxwell–Faraday
in the continuous gap.
:download:`All-current equations and finite operator bounds <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-separate-drive-and-FAC-all-current-equations-20261126.npz>`.

**Is this just an error in the native voltage measurement?** Apply
the same finite-equilibrium bound to the *independent* geographic
circuit. Its complete row on all physical currents is known. Transform
the row into the solve's compensated current coordinates, without
altering the field or rates. For each observer row :math:`g` the
dual defect of the known native adjoint :math:`z` is exactly
:math:`(h-Hz)+(g-h)`, where :math:`h` is the native row. For a
difference of observers use their signed row difference on the **same**
equilibrium. Subtracting two separately bounded absolute voltages
would throw away their common uncertainty.

.. csv-table:: Fixed drive, poloidal degree 208, signed mV on the 100 km footprint
   :header: "Geographic measurement", "Observed on 21-pattern rates", "Interval at exact finite equilibrium"

   Toroidal degree 208, +1.557, "−50.977 to +14.278"
   Toroidal degree 384, +32.158, "−21.032 to +45.492"
   256 minus 208, +8.680, "+0.671 to +16.693"
   320 minus 256, +19.974, "+16.512 to +23.395"
   384 minus 320, +1.948, "+1.308 to +2.580"
   384 minus 208, +30.601, "+19.517 to +41.642"

Thus the near-zero degree-208 measurement is not a validation pass.
The 256–320 band has a demonstrable contribution even after the
remaining current iteration. The last measured band is smaller but
is not a bound on the unmeasured harmonic tail. Neither the absolute
independent voltage nor its difference from the native voltage was
shown nonzero by this 21-pattern check on the fixed drive.
Reversing the current factorization order changes these bounds by
less than 0.00009 mV. Replaying the observer through solved rather than
physical current coordinates changes the sampled voltage by at most
0.000084 mV: the two floats contract large signed contributions in
different orders. Both the state-expansion discrepancy and an
unsigned floating-point error budget are saved. These are finite
operator checks, not bounds on the continuous physical quadrature.
:download:`Independent physical observation rows <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-separate-drive-and-FAC-geographic-circuit-rows-20261126.npz>`;
:download:`Geographic absolute, difference and band bounds on the same equilibrium <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-separate-drive-and-FAC-geographic-band-equilibrium-bounds-20261126.npz>`.

The drives are not three independent uncertainties. Retaining their
common magnetic residual gives a row :math:`c` and a small matrix
:math:`R` with :math:`|V_*u-cu|\leq\|Ru\|_2` simultaneously for
**every** drive combination :math:`u`. A QR factor preserves this
norm without storing another large field. The largest possible
centre-to-radius ratio is :math:`\|R^{-T}c^T\|_2` when :math:`R` is
nonsingular. Here its condition number is 12.2. For the independent
P208/T384 circuit the ratio is **0.687**: merely choosing a different
drive cannot prove nonzero voltage with this certificate. This is
not evidence that the voltage is zero. For P208/T208 the ratio is
1.049, but that is the observer already shown to omit a material
band. The interval on the fixed drive obtained by projecting the joint
form agrees with bounding that drive directly to within 0.000001 mV.

For a repeatable prospective check, fix the three coefficients
:math:`(-1,-0.66,-0.56)`, rounded from the best-separated P208/T384
direction of the 21-pattern certificate. Its current interval is
**[−4.711, +25.371] mV**. This is a diagnostic drive selected using the
data, not a second preselected success criterion. Keep the original
drive as well when checking the next solve.
:download:`Joint three-drive voltage error forms, both factorization orders
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-separate-drive-and-FAC-geographic-drive-family-equilibrium-bounds-20261126.npz>`.

**Next independent re-solve (27 patterns).** Repeat the six-direction
update, still without changing any source laws or fitting a voltage.
On the original fixed drive the independent 100 km result is **+19.327
mV** and the independent 500 km result **+0.317 mV**. The 100 km
measurement on the same rates at T208 is **−11.266 mV**; at T320 it
is **+17.382 mV**. On the diagnostic drive frozen above, P208/T384
gives **+9.626 mV**. The native 100 km voltage on the original fixed
drive is **+10.252 mV**. The closed-patch Ampère discrepancy is still
**41.87%** in the native field and **1.15%** in the independent
128-panel, order-96 field. The underlying 5,848-equation problem is
unchanged, so the preceding bound on its **exact solution** still
applies: at least **2.90 mV** of the new native +10.252 mV is still
unresolved iteration. This does not transfer a sampled shell error
or a time-history check from one set of rates to another.

Testing these 27 fields against **all 5,848 current equations** now
separates a finite-representation error from incomplete iteration.
These are enclosures of the *same* exact magnetic equilibrium,
not three different solutions obtained by changing a cutoff:

.. csv-table:: Signed voltage on the held-out 100 km lower circuit (mV)
   :header: "Drive", "Observer", "Measured", "Bound at exact finite equilibrium"

   Original fixed, Native field, +10.252, "+1.634 to +4.649"
   Original fixed, Geographic P208/T208, −11.266, "−30.14 to −6.58"
   Original fixed, Geographic P208/T384, +19.327, "+0.210 to +24.230"
   Diagnostic frozen at 21 patterns, Geographic P208/T384, +9.626, "+5.240 to +15.408"

For the three individual physical drives the independent P208/T384
intervals are **[+6.60, +43.63]**, **[−50.42, −11.14]** and
**[−45.12, −8.88] mV** (rounded outwards). The best joint
centre-to-radius ratio is now 2.03, up from 0.687; the result on
the *already frozen* diagnostic drive does not rely on this new
optimization. The fixed-drive difference T384 minus T208 is bounded
by **[+26.58, +34.58] mV**, and T384 minus T320 by
**[+1.71, +2.18] mV**. Thus neither further iteration in this current
space nor simply taking the near-zero result at the lower cutoff is
a remedy. The last measured band is not a bound on the remaining
spectral tail. These conclusions apply to the assembled magnetic work
and the specified physical observer, not to every representation or
to the boundary law in the continuum.
:download:`All current equations and native equilibrium bounds at 27 patterns
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-second-separate-drive-and-FAC-all-current-equations-20261126.npz>`;
:download:`Independent 100, 250 and 500 km equilibrium bounds and joint three-drive forms
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-second-separate-drive-and-FAC-all-circuit-equilibrium-bounds-20261126.npz>`.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-27-current-equilibrium-Faraday-20261126.png
   :alt: On the frozen drive the 100 km interval excludes zero at toroidal degrees 256, 320 and 384. On the original drive the degree-208 interval is negative and the degree-384 interval is positive.

   The diamonds are measurements, the bars are bounds from testing
   all finite current equations. They do not include observer tails.

Does the result depend on holding the *poloidal* cutoff fixed? Form the
poloidal bands from the physical source-to-circuit rows before applying
them to the currents. Subtracting already contracted voltages gives
the same bands to within 0.000003 mV but inherits roundoff from the
large common field. On the frozen drive the exact finite-equilibrium
bounds for P176 minus P144 and P208 minus P176 are **[−0.388, +0.533]**
and **[+0.032, +0.348] mV**, respectively. These bands are independent
of which toroidal cutoff is used. Subtract their upper bounds from
the lower bound at P208 to obtain conservative lower bounds on the
*same* solution (signed mV, rounded down):

.. csv-table:: 100 km diagnostic drive: minimum voltage after equilibration
   :header: "Toroidal degree", "P144", "P176", "P208"

   256, +2.86, +3.39, +3.74
   320, +3.85, +4.39, +4.74
   384, +4.35, +4.89, +5.23

Thus none of these nine observers can recover zero by finishing
the current iterations alone. This stronger conclusion is specific to
the frozen diagnostic drive. For example, at P144/T384 the bound on
the original fixed drive still includes zero. A positive lower bound
over the sampled cutoffs is not a bound on the infinite-degree limit.
:download:`Independent poloidal and toroidal band bounds on the same equilibrium
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-second-separate-drive-and-FAC-component-and-footprint-equilibrium-bounds-20261126.npz>`.

The larger 500 km footprint is less sensitive to its observer: at
equal P/T cutoffs 144, 176 and 208 its fixed-drive voltages are
**+0.243, +0.371 and +0.317 mV**. For the 100 km circuit they are
**+95.19, +21.79 and −11.27 mV** at those same cutoffs. The 500 km
result is encouraging at a coarser spatial scale, but its maximum
at P208/T208 over the normalized three-drive span is **2.89 mV**, not
0.317 mV. The 100 km equilibrium certificate does not certify a
different footprint. As a check, compute the 250 km and 500 km
geographic bounds directly from their own complete observation rows.
Using the 21-pattern fields without a dedicated adjoint for
either control gives about **±1.1 V** and **±0.9 V** respectively
on the fixed drive. These are loose error bounds, **not** measured
voltages. Do not use them to claim these controls fail or pass;
a useful equilibrium certificate would need a better adjoint for
each control, more accurate current equilibrium, or both. At 27
patterns the bounds shrink to about **±0.40 V** and **±0.32 V**,
still too wide for either conclusion.
:download:`Separate geographic bounds for the 100, 250 and 500 km circuits
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-separate-drive-and-FAC-all-circuit-equilibrium-bounds-20261126.npz>`.

As a separate transfer check, use the field knots selected on the
21-pattern rates without moving any of them. On the 27-pattern
currents, the 72-panel and uniform 96-panel maximum closed-patch
errors are **6.030% and 6.029%** at 1.12 Earth radii, and **1.168%
and 1.168%** at 1.27. The next frozen 144-panel field gives **0.569%
and 0.514%**, agreeing with the 192-panel control at the precision
shown. All use longitude order 80. They measure the new currents
without changing the toroidal work used to solve them.
:download:`Transferred shell field at 1.12 Earth radii <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-second-separate-drive-and-FAC-shell-112-K96-192-m80-frozen-field-20261126.npz>`;
:download:`transferred shell field at 1.27 Earth radii <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-second-separate-drive-and-FAC-shell-127-K96-192-m80-q10-frozen-field-20261126.npz>`.
:download:`27-pattern physical solve <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-second-separate-drive-and-FAC-switch-20261126.npz>`;
:download:`27-pattern independent circuit measurements and geographic rows <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-second-separate-drive-and-FAC-circuits-20261126.npz>`;
:download:`27-pattern finite current enclosures <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-second-separate-drive-and-FAC-enclosures-20261126.npz>`.

At 21 patterns the additional 3,864 FAC tests retain **82.89%** of their original
dual norm on the fixed drive, slightly more than at fifteen patterns;
**98.53%** of their remaining squared norm is at orders 0–32. The
selected three equations alone leave only :math:`2.3\times10^{-10}`
of their original joint norm. This is why closure on them is an
insufficient validation target. About 71.0% of the remaining
squared norm is in the thirteen interior apex cells covering
:math:`1.185\text{–}1.380\,R_E`; only 3.85% is in the eight
highest cells above :math:`1.440\,R_E`. These are current-work norms
in traced coordinates, not percentages of the voltage or magnetic
energy. This source defect is not confined to the separator.
The next search directions are reproducible from the measured
equations alone: apply ``refinement_current_directions`` to the
archived ``after`` work rows in the same current-density metric. The
three principal cosines between these FAC directions from the 15- and
21-pattern solves are 0.9964, 0.9892 and 0.9779; the directions for
the fixed drive have cosine 0.9940. Thus both solves identify similar
unrepresented source shapes. Their amplitudes and voltage effects
remain unknown until their magnetic work is included and re-solved.
The three 21-pattern residual sources have been frozen, without
referring to any voltage. Integrating the meridional FAC density
independently on the full 48-cell chart gives relative net currents
below :math:`3\times10^{-16}`. The maximum normalized source-density
inner product with any of the three retained finer FACs is
:math:`5.3\times10^{-10}`. The normalized six-source density Gram
has minimum eigenvalue 0.022. This excludes a duplicate source;
it is not a substitute for measuring magnetic self and mutual work
with all retained volume, potential and sheet fields.

Use the 27-pattern rates as a prospective test of the *already frozen*
source directions. The full current-test residual retains **83.25%**
of its original norm on the fixed drive; 98.55% of its square is at
orders 0–32. Write :math:`D` for the three frozen contrast-density
columns, :math:`G` for their density Gram, and :math:`r` for the
three new full test-work rows. The squared dual norm captured by
their span on drive :math:`u` is
:math:`u^T(rD)G^{-1}(rD)^Tu`. Compared with the full Riesz norm,
the frozen span captures **99.93%** of the remaining squared defect
on the fixed drive and **at least 99.65% for every combination of
the three drives**. This predicts the source *directions*, not
their magnetic amplitudes: the work defect and the Faraday voltage
have different units and different tests.
:download:`Full current-work residual on the 27-pattern rates
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-second-separate-drive-and-FAC-all-apex-tests-20261126.npz>`.

The next magnetic assembly retains the original three FACs and adds
the three frozen sources as independent columns; it does not add any
upper-boundary drives. Integrating all six densities directly agrees
with the work-derived density Gram to :math:`1.5\times10^{-15}`
in normalized overlaps. The complete **poloidal** six-by-six magnetic
work reproduces the original three-by-three block without change.
The source pairing and the separately evaluated magnetic volume
integral agree to :math:`1.9\times10^{-15}` in relative Frobenius
norm. After projection onto the three retained fields, the residual
poloidal energy of the three added fields is **85.55–99.72%** of
their own energy (generalized eigenvalues). Thus their useful density
independence also survives magnetic reconstruction in this component.
Three eight-node toroidal controls, including shells near 1.12 and
1.27 Earth radii, reproduce the retained three-by-three blocks
without change. On the first eight nodes the old-source columns also
replay on every one of the 5,845 original FAC and sheet tests.
These are partial magnetic assembly checks, not a six-FAC re-solve.
Before accepting such a solve, use a **common** refined shell space
for old and new fields, not only for observing their currents.
:download:`Nested six physical current sources <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-separate-drive-and-FAC-nested-six-FAC-sources-20261126.npz>`;
:download:`Six-source Green-work provenance and array checksum <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-nested-six-FAC-poloidal-work-20261126.json>`.
The full numerical Green arrays are the adjacent file with the same
stem and suffix ``.npz``; the documentation need not copy them.
:download:`Prospective extra FAC shapes, joint density Gram and charge checks
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-separate-drive-and-FAC-prospective-FACs-20261126.npz>`.
:download:`Independent checks on all 48 apex cells and 81 longitude orders <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-separate-drive-and-FAC-all-apex-tests-20261126.npz>`.

The magnetic check isolates a distinct error. Each patch compares
:math:`\oint b_T\cdot d\ell` with the transported volume plus sheet
current (in the normalized magnetic units). A poloidal gradient on
the sphere has zero circulation. Split the original-current response
into that driven directly by the magnetosphere and that required by
the finer FACs; add the direct fine FAC field as a third contribution.
On the fifteen-pattern worst closed patch those signed defects are
**−15.81, −28.35, +1.82 percentage points** of the largest closed
enclosed current. The 383 local apex-cell redistributions alone
contribute **−44.04 points** across the first two loads; other old
currents partly cancel them. This patch at :math:`1.12\,R_E` has
a perimeter of about 3,100 km. It is not a point value at the sheet.
:download:`15-pattern signed budget <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-global-residual-enclosure-load-budget-20261126.npz>`;
:download:`21-pattern budget, all drives and both edge quadratures <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-separate-drive-and-FAC-enclosure-load-budget-20261126.npz>`.

On the **21-pattern currents**, restrict the same load by exact knot
insertion and solve two nested shell Poisson problems on identical
geometry and quadrature. The maximum closed-patch error on the
:math:`1.12\,R_E` sphere falls from **42.02% to 6.05%** with 48 → 96
meridional panels at fixed longitude order 80. Refining just the
integration from (288 longitudes, order 10) to (384, 12) changes
neither by 0.00001 percentage points. Raising the field order to
96 on that finer quadrature gives **42.03% and 6.05%**. For the same
48 → 96 comparison at :math:`1.27\,R_E` the maxima are **11.12% and
1.17%**, normalized to that sphere's largest closed enclosed current.
The two radii have different sets of closed patches.

An independent field integral of the gradient difference recovers the
increment in **every** shell self and mutual magnetic-work entry
(relative matrix discrepancy below :math:`4\times10^{-11}` of the
increment). The total toroidal energy on the two spheres changes by
only **0.00319% and 0.00215%**, respectively. One extra magnetic
field generated by the local patch family, projected by energy, gives
**38.44%** at the first sphere: attribution to this family does not
imply that one correction field suffices. This isolates a meridional
field error on resolved Ampère loops. It does **not** bound gap energy
or prove this error causes the remaining Faraday voltage.
:download:`Shell tests, sources, cross terms and contours <../validation/igrf_interface_transmission_2026-10-24/fixed_current_shell.py>`;
:download:`nested fields, 1.12 Earth radii <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-separate-drive-and-FAC-shell-112-K48-96-m80-20261126.npz>`;
:download:`finer quadrature <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-separate-drive-and-FAC-shell-112-K48-96-m80-q12-20261126.npz>`;
:download:`higher longitude order <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-separate-drive-and-FAC-shell-112-K48-96-m96-q12-20261126.npz>`;
:download:`second sphere <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-separate-drive-and-FAC-shell-127-K48-96-m80-q10-20261126.npz>`.

**Can fewer panels represent the currents?** Starting from 48 panels,
bisect 24 intervals in the joined meridional chart and leave the others
unchanged. Rank them by either the magnetic energy of the missing field
or the weak Ampère residual of the *coarse* field. The latter measures
transported current minus magnetic work on individual interior
closed-chart spline tests, summing squared longitude moments. It needs
no finely solved field and uses no test circuit. The same knots apply
to all currents and both sides of each interface at a given radius.

.. csv-table:: Worst signed-current discrepancy in magnitude, percent of the largest closed enclosed current on that sphere and drive
   :header: "Radius", "48 panels", "72 (energy)", "72 (current)", "96 panels", "144 (current)", "192 panels"

   1.12, 42.020, 7.730, 6.053, 6.051, 0.570, 0.570
   1.27, 11.118, 10.222, 1.171, 1.171, 0.516, 0.516

The second local refinement starts from all 96 panels; 144 is **not**
a refinement chosen from the first 72. Longitude order is fixed at 80.
The order-4 and order-8 perimeter quadratures on the 192-panel fields
agree to better than :math:`2\times10^{-9}` percentage points.
At 192 panels, increasing the field order to 96 and integrating on
the finer (384, 12) geometry gives **0.288% and 0.170%**. Thus
longitude representation becomes relevant after the meridional error
has fallen. These observations are not a continuum error bound.

Freeze the 72-panel knot selections and apply the fields to the
three individual upper drives **without reselecting any interval**.
The largest difference from the full 96-panel worst-loop discrepancy
is 0.010 percentage points at 1.12 and 0.019 at 1.27. The individual
96-panel discrepancies at 1.12 are still 9.74%, 9.08%, and 16.33%;
this tests transfer of the field space, not acceptance of those rates.
An eventual gap assembly must use one shared field space at each
radius for all self and mutual terms, including the compact fields.
These shell comparisons have not been substituted into that assembly.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-separated-current-fields-20261126.png
   :alt: Re-solving 12, 15, and 21 current patterns reduces the 100 km and 500 km Faraday errors. On the unchanged 21-pattern currents the Ampère error decreases independently with meridional field refinement.

   Left: three re-solves in increasingly rich current spaces, after
   admitting the finer FACs. Right: no re-solve; only the magnetic
   field used to observe those final currents changes. Each radius
   has its own closed-current normalization.

:download:`Local selection at 1.12 <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-separate-drive-and-FAC-shell-112-K48-96-m80-energy-and-current-knots-20261126.npz>`;
:download:`local selection at 1.27 <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-separate-drive-and-FAC-shell-127-K48-96-m80-q10-energy-and-current-knots-20261126.npz>`;
:download:`96 → 192 at 1.12 <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-separate-drive-and-FAC-shell-112-K96-192-m80-energy-and-current-knots-20261126.npz>`;
:download:`96 → 192 at 1.27 <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-separate-drive-and-FAC-shell-127-K96-192-m80-q10-energy-and-current-knots-20261126.npz>`;
:download:`order 96 at 1.12 <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-separate-drive-and-FAC-shell-112-K96-192-m96-q12-20261126.npz>`;
:download:`order 96 at 1.27 <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-separate-drive-and-FAC-shell-127-K96-192-m96-q12-20261126.npz>`.
Each packet has an adjacent JSON containing the exact step, input
hashes, physical patch coordinates, knots and source. To replay an
individual drive, pass the pilot packet with
``--frozen-knots PILOT.npz --drive 0`` (or 1, 2) to
``fixed_current_shell.py``, keeping its radius and parent panel counts.

To reproduce the fifteen-direction solve without re-integrating
unmodified fields, run the following from the repository root with
the experimental validation modules on ``PYTHONPATH``. Use a fresh
output directory ``scratch``; the source packets and their geometry
are checked against the archived hashes.

.. code-block:: bash

   v=docs/validation/igrf_interface_transmission_2026-10-24
   g="$v/bisected-apex-Green"
   sol="$v/bisected-apex-compact-incremental-switch-20261126.npz"
   factor="$v/bisected-apex-compact-current-system-factor-20261126.npz"
   rates="$g-second-current-rates-20261126.npz"
   response="$g-old-current-response-to-finer-FACs-20261126.npz"
   prior="$g-compensated-current-switch-20261126.npz"
   python "$v/current_krylov.py" prepare "$scratch/current" "$sol" "$rates" "$response" \
       "$prior" "$g-compensated-all-current-equations-20261126.npz" "$factor"
   python "$v/current_krylov.py" field "$scratch/field" "$sol" "$rates" "$prior" \
       "$scratch/current.npz" "$g-global-residual-direction-20261126.parts"
   python "$v/current_krylov.py" solve "$scratch/switch" "$sol" "$rates" "$response" \
       "$prior" "$scratch/current.npz" "$factor" "$scratch/field.npz"

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-C3-source-shape-budget-20261126.png
   :alt: Longitude has the larger FAC density error, but restoring the apex-radius profile changes the signed total voltage by 19.10 mV, compared with minus 1.31 mV for longitude.

   Different quantities: the left panel measures a current density in
   the traced chart; the right measures work on a particular magnetic
   response. Neither uses a fit to the measured voltage.

.. figure:: ../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-fixed-drive-field-checks-20261126.png
   :alt: Signed 100 km loop voltages versus angular cutoff for three fixed drives, beside closed-patch Ampère defects in the actual and independently refined toroidal fields.

   Left: the zero target is an equation, not an adjustable voltage.
   Right: the physical currents are identical across all six
   reconstructions. Each region is normalized by its own largest
   enclosed current on that drive. The first field is the one used
   by the solve; the following fields are independent reconstructions.

:download:`Signed high-degree measurements and reusable physical rows
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-corrected-C3-highbands-20261126.npz>`.

**Why magnetic energy alone is not a sufficiently local test.** On
native shell 37 (:math:`r/R_E=1.12271546`), near the lowest Ampère
contours, compare the toroidal self and mutual work on these same
rates by integrating the sources against the potential and by integrating
the magnetic fields. The two Gram matrices agree within
:math:`4.1\times10^{-11}` relative across the five rules. Holding the
longitude order (80) and geometric quadrature (384, 12) fixed, 48→128
meridional panels increases the three diagonal works by only
**0.00319%, 0.00395%, 0.00262%**. The five compact high-order fields
in the actual solve add less than :math:`1.4\times10^{-8}` percent
on this shell. This is a shell test, not a whole-gap bound or an energy
balance in time. The much larger closed-patch circulation errors above
are consistent with a well-resolved *integrated* work and a much less
accurate *local derivative* of the potential.
:download:`Direct field and source work on the 128-panel shell
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-C3-shell37-K128-m80-v384-q12-20261126.npz>`.

Contracting just the three rates could hide errors on the other tests.
Integrating the same shell field against **each** of the 5,845 FAC and
sheet current tests recovers the signed three-by-three source-work
matrix within :math:`6.6\times10^{-13}` relative across all five
rules. Divide each row by the square root of its native total magnetic
self-work. In the Euclidean norm of these scaled rows, changing from
the actual 48-panel field (including the five compact fields) to 128
panels changes the three drives' shell work by **0.00761%, 0.00895%,
0.00683%**. The denominator is the same row norm for the actual field.
This independently checks that *on this shell* the large circulation
error does not imply a similar error in current-test work.
:download:`All 5,845 signed shell work rows at 128 panels
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-Green-all-current-work-shell37-K128-m80-v384-q12-20261126.npz>`.

To replay the physical tests on the archived **same rates**, set
``v=docs/validation/igrf_interface_transmission_2026-10-24`` and use a
fresh output directory for ``scratch``. The saved predictor used the
change from the previous poloidal work to choose its first step; the
full-row residual uses the actual upper force. The current predictor
also uses that direct force. The re-equilibration estimate above
quantifies the difference; do not mix archived and new rates.

.. code-block:: bash

   enriched="$v/bisected-apex-compact-incremental-switch-20261126.npz"
   rates="$v/bisected-apex-Green-corrected-current-rates-20261126.npz"
   factor="$v/bisected-apex-compact-current-system-factor-20261126.npz"
   field="$v/bisected-apex-P28-all-degree-switch-energy-20261126.npz"
   python "$v/green_switch_iteration.py" residual "$scratch/equations" "$rates" "$field" "$factor" \
       "$v"/bisected-apex-Green-corrected-current-rows-??-??-20261126.npz
   python "$v/observe_current_rates.py" "$scratch/footprints" "$enriched" "$rates" \
       --circuits "$v"/bisected-apex-compact-incremental-independent-q*-*-20261126.npz \
       --enclosures "$v/bisected-apex-compact-field-enclosures-20261126.npz" \
       "$v/bisected-apex-enclosures-128-m96-20261126.npz"
   python "$v/observe_current_rates.py" "$scratch/angular" "$enriched" "$rates" \
       --anchor "$v/bisected-apex-compact-incremental-independent-q8-0_3_7-20261126.npz" \
       --bands "$v"/bisected-apex-T384-physical-C3-rows-???-???-20261126.npz
   second="$v/bisected-apex-Green-second-current-rates-20261126.npz"
   test="$v/bisected-apex-Green-second-held-out-test-work-20261126.npz"
   python "$v/observe_current_rates.py" "$scratch/footprint-work" "$enriched" "$second" \
       --field-budget "$factor" "$v/bisected-apex-matched-P96-projected-source-q12-20261126.npz" \
       "$v/bisected-apex-compact-incremental-independent-q8-0_3_7-20261126.npz" \
       "$v/bisected-apex-Green-second-C3-drive-subspace-20261126.npz"
   python "$v/green_footprint_adjoint.py" "$scratch/adjoint" "$enriched" "$second" "$factor" "$test"
   python "$v/green_footprint_adjoint.py" "$scratch/bound" "$enriched" "$second" "$factor" "$test" \
       --check "$scratch/adjoint.npz" "$v/bisected-apex-Green-second-all-current-residual-20261126.npz"
   python "$v/green_footprint_adjoint.py" "$scratch/increment" "$enriched" "$second" "$factor" "$test" \
       --refine "$scratch/adjoint.npz" "$scratch/bound.npz"
   python "$v/green_footprint_adjoint.py" "$scratch/increment-bound" "$enriched" "$second" "$factor" "$test" \
       --refine "$scratch/adjoint.npz" "$scratch/bound.npz" \
       --check "$scratch/increment.npz" "$v/bisected-apex-Green-second-all-current-residual-20261126.npz"
   shape="$v/bisected-apex-Green-C3-source-shape-budget-20261126.npz"
   fine="$v/bisected-apex-Green-L2-fine-current-directions-20261126.npz"
   python "$v/closed_fac_coverage.py" "$v" "$scratch/fixed-apex-tests" --apex-voltage "$fine" "$shape"

To replay the restricted solve, use the saved, separate poloidal
and per-shell toroidal field measurements. Each command refuses
to overwrite an existing result. The current choices come from
applied drives: the perimeter file below is used only to report
voltages after solving.

.. code-block:: bash

   rows="$v/bisected-apex-Green-second-all-current-residual-20261126.npz"
   direction2="$v/bisected-apex-Green-current-second-directions-20261126.npz"
   fineP="$v/bisected-apex-Green-fine-directions-poloidal-work-20261126.npz"
   fineT="$v/bisected-apex-Green-fine-directions-toroidal-work-20261126.parts"
   base="$v/bisected-apex-Green-second-native-C0-C3-C7-perimeters-20261126.npz"
   python "$v/green_switch_iteration.py" apex-directions "$scratch/fine-current" "$enriched" "$second" \
       "$factor" "$rows" "$v/bisected-apex-Green-next-apex-space-poloidal-20261126.npz" \
       "$v/bisected-apex-Green-next-apex-space-toroidal-20261126.parts"
   python "$v/green_switch_iteration.py" apex-step "$scratch/span" "$enriched" "$second" \
       "$factor" "$rows" "$fine" "$fineP" "$fineT" "$base" "$rates" "$direction2"
   geo="$v/bisected-apex-Green-fine-directions-C3-geographic"
   python "$v/apex_perimeter_check.py" compare "$scratch/independent" "$enriched" "$scratch/span.npz" \
       "$v/bisected-apex-Green-second-C3-drive-subspace-20261126.npz" "$test" \
       "$geo-P208-q16-n512-20261126.npz" "$geo"-T384-q16-n512-*-20261126.npz

:download:`Independent 28-panel physical source work
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-matched-P96-projected-source-q12-field28-20261126.npz>`;
:download:`signed voltages and reusable radial energy factors
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-compact-incremental-radial-fields-20261126.npz>`.

.. code-block:: bash

   python "$v/compact_current_field.py" "$v" "$scratch/five-pairs" "$sol" \
       "$v/bisected-apex-T-independent-through384-resolved-shells-20261126.npz" \
       --degree 208 --field-rule 48 80 288 10
   python "$v/periodic_radial_reconstruction.py" "$v" "$scratch/refined-radial" \
       --matched-source "$sol" --paths 0 3 7 --source-order 12 --field-panels 28
   enriched="$v/bisected-apex-compact-incremental-switch-20261126.npz"
   p14="$v/bisected-apex-matched-P96-projected-source-q12-20261126.npz"
   python "$v/periodic_radial_reconstruction.py" "$v" "$scratch/radial-fields" \
       --compare-fields "$enriched" "$p14" "$scratch/refined-radial.npz"
   python "$v/radial_current_work.py" "$v" "$scratch/r0" "$enriched" "$scratch/radial-fields.npz" \
       --degree 96 --max-order 1 --intervals 0 1
   python "$v/radial_current_work.py" "$v" "$scratch/r1" "$enriched" "$scratch/radial-fields.npz" \
       --degree 96 --max-order 1 --intervals 1 2
   python "$v/radial_current_work.py" "$v" "$scratch/check" "$enriched" "$scratch/radial-fields.npz" \
       --check "$scratch/r0.npz" "$scratch/r1.npz"
   python "$v/poloidal_current_spectrum.py" "$v" "$enriched" "$scratch/radial-fields.npz" \
       "$scratch/source-check" --shell 204
   # Store the sources of the three physical responses, not one
   # point-by-current-by-harmonic array. Intervals can be split.
   python "$v/poloidal_current_spectrum.py" "$v" "$enriched" "$scratch/radial-fields.npz" \
       "$scratch/full-spectra" --intervals 0 34
   python "$v/poloidal_rate_energy.py" "$v" "$enriched" "$scratch/radial-fields.npz" \
       "$scratch/work" --spectra "$scratch/full-spectra.npz" \
       --perimeter-work "$p14" "$scratch/refined-radial.npz"
   python "$v/radial_green_response.py" "$scratch/green" "$scratch/work.npz" \
       "$scratch/radial-fields.npz" "$scratch/full-spectra.npz"
   python "$v/ribbon_field_projection.py" "$v" "$scratch/footprint" \
       --paths 0 3 7 --radii 1.08 1.24134618 1.35 1.45 \
       --cutoffs 64 96 144 176 208 256 320 384 --orders 36 56 76
   python "$v/ribbon_field_projection.py" "$v" "$scratch/shell63" \
       --paths 0 3 7 --radii 1.241346179556855 --solution "$sol" \
       --cutoffs 64 96 144 176 208 256 320 --field-rule 48 80 288 10 \
       --observe 384 10 --observe 512 14 --observe 768 20
   python "$v/ribbon_field_projection.py" "$v" "$scratch/shared-shell63" \
       --solution "$sol" --cutoffs 144 176 208 --compare-field "$scratch/shell63.npz"
   python "$v/cap_ring_work.py" "$v" "$scratch/cap-shell63" "$sol" \
       "$scratch/shell63.npz" --check-shell
   python "$v/cap_ring_work.py" "$v" "$scratch/cap-T-80" "$sol" \
       "$v/bisected-apex-support-toroidal-q8-0_3_7-20261125.npz" --rule 80 513
   python "$v/cap_ring_work.py" "$v" "$scratch/cap-P-80" "$sol" \
       "$v/bisected-apex-support-poloidal-q8-0_3_7-20261125.npz" --rule 80 513
   python "$v/cap_ring_work.py" "$v" "$scratch/cap-budget" "$sol" \
       "$v/bisected-apex-m80-independent-q8-0_3_7-20261126.npz" \
       --budget "$scratch/cap-P-80.npz" "$scratch/cap-T-80.npz"
   python "$v/periodic_footprint_work.py" native-cap "$v" "$scratch/native-P96" \
       "$sol" --paths 0 3 7

The **complete** eight-point test includes toroidal as well as poloidal
work. The following voltages use the *unchanged* 24-cell rates and
geographic degree 208. The two maxima can occur on different drives;
only the last two columns add to the eight-point maximum.

.. csv-table:: Total Faraday voltage; zero is the physical target (mV)
   :header: "Circuit", "Four-point max", "Eight-point max", "Solved on eight-point worst drive", "Reconstruction minus solved"

   0 (represented),86.84,56.11,0.00,+56.11
   3 (100 km),257.68,200.76,+74.45,+126.32
   7 (500 km),173.56,96.09,+1.54,+94.55

Refining the toroidal integral alone changes its signed operator by
at most 1.16 mV on these three circuits. The geographic angular cutoff
is a *different* issue: at eight radial points circuit 7 changes
only from 96.24 to 96.09 mV over degrees 144–208, but circuit 3
changes from 466.93 through 266.26 to 200.76 mV. The source-sampling
change is predominantly low-degree on **both** circuits; that does
not make the **total** narrow-circuit voltage angularly converged.
:download:`Eight-point complete independent voltages and physical drives
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-support-switch-q8-0_3_7-20261125.npz>`.

The refined, 5,141-current switch also has a separate toroidal
radial-quadrature check. At fixed rate the 191-to-278-shell change
is at most **0.000488 V** over the original 13 circuits on the four
preselected drives. The largest relative change of the directly
integrated toroidal energy Gram on their span is
:math:`1.07\times10^{-5}`. Feeding the work change back through
the rate equations to *first order* changes the independent voltage
by at most **0.00741 V** on all 19 geographic circuits. This is not a second
solve, a bound on untested drives, or a test of the shell's angular
resolution. See the :download:`same-rate field work and sensitivities
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-refined-radial-control-20261125.npz>`.

An angular field control uses the **same 191 shells**, not the 278-shell
radial control above. Keep the quadrature, all 5,141 source currents
and the three physical drives of the common observer fixed, and expand
only the toroidal scalar from apex orders 0--64 to 0--80. On circuit 3
the toroidal voltage rises by **29.92 mV** on its own drive; the
difference to the common degree-208 geographic toroidal voltage is
now **52.12 mV**, previously 82.04 mV. The corresponding toroidal
changes on circuits 0 and 7 are −0.75 and −0.81 mV.

The finer toroidal energy increases in every direction on this
three-drive span, as a nested Poisson trial requires. Its generalized
relative gains are :math:`1.69\times10^{-8}` to
:math:`8.65\times10^{-8}`. The full toroidal energy Gram agrees
with the work on the currents, including their mutuals, to
:math:`2.70\times10^{-13}` relative. Applying the change of work
back to the original equations to first order changes the total
common geographic voltage on circuit 3 by **−2.11 mV** on that
drive. The direct change of the toroidal field observation and the
change of the rate are different quantities. This is not a re-solve
with additional FACs or a time-history energy check.
See the :download:`matched-shell field, work and rate sensitivity
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-shell-m80-20261125.npz>`.

Independent current check
~~~~~~~~~~~~~~~~~~~~~~~~~

Compare magnetic curl and transported FAC independently of the voltage. For all 81 switch drives, retain every current and
sheet on the 12- and 24-cell rates. At radii 1.08, 1.30 and 1.49
the operator-norm differences across geographic degrees 1--8,
relative to the largest transported-current response, are below
:math:`1.6\times 10^{-8}` on both evaluation rules. This tests the
radial Ampère relation on broad scales; it is not a fine-scale check
of every current component. Download the :download:`current and
curl harmonics <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-total-ampere-20261125.npz>`.

There is a stricter test on finite patches. For each actual sphere at
1.12, 1.27 and 1.45 reference radii, integrate the transported volume
FAC and any separating sheet inside a patch. Independently integrate
the reconstructed magnetic field around its edge. The poloidal part
is a gradient on the sphere and has zero closed circulation. For the
new closed FACs the reference uses exact radial primitives and
longitude integrals in *field-line labels*, with opposite radial
signs on the two legs. The spheres are observation surfaces, not
conducting endpoints. There are 96 enclosures, including 40 crossing
the separator; all are also measured at a second edge quadrature.

This exposes an angular resolution limit concealed by a broad
harmonic check. For each physical longitude order, combine its sine
and cosine as a phase amplitude; take the largest absolute defect
over profiles and enclosures and divide by the largest true enclosed
amplitude at that same order. At current order 66 the error changes
from 1.60% to 0.24%, and at current order 80 from **12.40% to
0.21%**, between magnetic rules (48 meridional panels, order 80)
and (64 panels, order 96). These are per-current tests, **not**
errors of the coupled current rate. The endpoint currents and all
their associated sheets are identical on the two rules.
:download:`Signed volume, sheet and magnetic perimeter measurements
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-m80-finite-current-enclosures-20261126.npz>`.

On the earlier 5,141-current rates, the largest defect is 0.361%
and 0.109% of the largest net enclosed response, respectively. That
scale is dominated by separator-crossing patches. For the **wholly
closed** patches alone the corresponding errors are 20.09% and
12.04% of the largest closed-patch response. Thus sub-percent error
on the global scale does not certify the weaker local currents.
The new-rate test must use the same physical enclosures and report
both scales.

On the 5,845-current re-solve the independent broad radial curl and
transported currents agree to within :math:`1.57\times10^{-8}`
relative to the peak response across the same three broad-harmonic
tests. That does not ensure local accuracy. With 80 meridional panels
and magnetic order 88, the 96 finite enclosures give errors of 0.015%
for the caps, 0.038% for separator-crossing paths and **9.34%** for
wholly closed paths, each relative to the largest enclosed response
of its own group. Relative to the largest overall response the error
is 0.068%. The weakest group is not discarded.
:download:`Broad magnetic curl versus all transported currents
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-m80-total-ampere-20261126.npz>`;
:download:`finite enclosures on the identical rates
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-matched-meridian-current-20261126.npz>`.

**Distinguish the field in the solve from a finer independent
reconstruction.** On these original order-80 current rates, the
actual 48-panel, order-80 field has a **20.46%** worst closed-patch
circulation defect. Adding just the compact fields at order 140
changes it to **19.96%**. The finer meridional reconstruction below
is therefore measuring a different field on the same prescribed
currents; its 1.44% result cannot certify the 48-panel field.
:download:`Both circulations against the same physical current
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-compact-field-old-rates-ampere-20261126.npz>`.

A separate fixed-size test includes the physical FAC support edges
as meridional knots on the closed charts. No contour chooses a
knot. Keep the same 48 panels, seventh-degree trial, pole gauge,
cap knots and longitude order on both sides of the comparison.
Wholly closed defects change from 20.46% to 13.62% on the first
integration and 20.46% to 13.60% on the finer one. Comparing the
**signed operators** on every closed patch and all drives gives up
to 0.80 percentage point of integration sensitivity in the aligned
field; the difference of the two maxima alone understates this.
At the same coefficient count, using a quintic on 50 panels to
allow a jump of the fifth derivative gives **14.47%**, not a
further improvement. Do not adopt a different spline degree or
claim current convergence from these controls.
:download:`Equal-size knot placement at finer integration
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-source-knots-k48-geometry96-old-rates-20261126.npz>`;
:download:`equal-size quintic control
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-source-knots-p5-k50-geometry96-old-rates-20261126.npz>`.

The six largest wholly closed errors on the finest of those four
rules are all on the lowest test sphere (:math:`r=1.12`), on both
legs. The worst is patch 45, leg 0, with apex radii 1.38--1.43
and apex longitudes 0.685--0.82 radians. Its perimeter is 2,434 km:
this is not a pointwise test at the separating sheet. On this same
patch the error norm is 11.91% with 64 meridional panels and 9.34%
with 80, at the same magnetic longitude order 88. On the *fixed*
drive maximizing the latter, the added FAC phases 65--80 contribute
less than 0.001 percentage point of the 9.34%. To obtain this split,
subtract the volume and sheet rows from the circulation row, apply
the solved rates in each set of current columns, and sum their
**signed** contributions on that drive. Thus adding still more
longitude modes is not indicated by this local residual.

Keeping the currents, order 88, perimeter quadrature and all 96
enclosures fixed, the worst closed-region error decreases to
**3.69% at 96 meridional panels and 1.85% at 112**. The original
worst patch falls to 2.44% and 0.84% of the same group scale.
The maximum moves to a different patch: reporting the original
one alone would understate the remaining error. At 112 panels
the separate cap and separator-crossing groups are within
0.0030% and 0.0042% of their respective scales.
:download:`96-panel rate check
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-matched-enclosures-96-m88-20261126.npz>`;
:download:`112-panel rate check
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-matched-enclosures-112-m88-20261126.npz>`.

At 128 panels the worst wholly closed error is 1.466% at
longitude order 88 and 1.438% at order 96. On the leg-zero
contiguous apex intervals [1.31, 1.38] and [1.38, 1.43], at
longitudes [0.685, 0.82], the latter rule gives 1.436% and
0.516%. The independently integrated union gives 1.086%.
The two **signed operators** add to the union within
:math:`3\times10^{-7}` percentage point of the same current scale.
The common edge partly cancels; it is not the entire residual.
:download:`128-panel, order-88 check
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-matched-enclosures-128-m88-20261126.npz>`;
:download:`same panels at order 96
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-matched-enclosures-128-m96-20261126.npz>`.

**Is the transported current itself wrong on these patches?** At
each radius with wholly closed enclosures, select the worst one on
each leg by the original 80-panel result. Evaluate the prescribed
2020 degree-13 IGRF on the actual sphere. At fixed :math:`r`,

.. math::

   F_r = \mathbf B_0(\mathbf X)\cdot
         (\partial_u\mathbf X\times\partial_v\mathbf X)_r,
   \qquad \delta I = \int f(u,v)\,(F_r/F_{\rm apex}-1)\,du\,dv .

Here :math:`f` is the transported current in the oriented patch;
the two flux measures share that orientation. Integrate all 5,845
physical current coordinates on the same nodes and apply all 81
solved drives. On the four selected patches (both legs at radii
1.12 and 1.27), the sampled flux ratio differs from unity by less
than :math:`2\times10^{-9}`. The norm of the change in enclosed
current is less than :math:`2.5\times10^{-9}` **of the corresponding
80-panel circulation defect**. Independently replaying the original
source integral differs by less than :math:`1.2\times10^{-6}` of
that defect. This excludes traced flux transport as an explanation
**on these patches**; the third sphere has no wholly closed test
patch. It is not an interface or energy check.
:download:`Direct IGRF flux, both quadratures and complete current rows
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-closed-patch-IGRF-flux-20261126.npz>`.

Crossed runs distinguish field approximation from measuring its
perimeter. Keep all 5,141 rates fixed. With 48 meridional panels,
increasing the magnetic longitude order from 80 to 88 changes the
order-80 FAC error from 12.40% to 1.34%, but changes the closed-region
rate error only from 20.09% to 20.01%. At fixed magnetic order 88
the latter falls to 12.05% (64 panels) and 9.42% (80 panels).
At orders (64 panels, 96 modes), changing only the geometry quadrature
from (288 longitudes, order 10) to (384, 12) changes none of these
percentages to the precision shown. The closed-patch error is not
just the last included Fourier mode, nor just edge quadrature.
:download:`Crossed field and quadrature measurements
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-m80-meridian-current-enclosures-20261126.npz>`;
:download:`signed tests of the earlier current rates
<../validation/igrf_interface_transmission_2026-10-24/bisected-apex-baseline-meridian-current-20261126.npz>`.

An independent shell-energy bound
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a prescribed closed FAC, the transported charge supplies a second
way to construct a tangential field on a sphere. In oriented apex
coordinates let :math:`f\,du\,dv` be the signed radial current
measure (in the benchmark's normalized units). The one-form
:math:`\beta=-\big(\int_u^R f(u',v)\,du'\big)dv` has exactly this
curl. It is zero on the caps and at the separator; opposite outward
currents and chart orientations give the same tangential trace on
the two sides of the turn. Let :math:`b_0` denote its vector field.
Subtracting any scalar gradient preserves its circulation. This is a
way to check the existing magnetic solve, not a replacement for the
magnetic field: an arbitrary curl-admissible field need not be
divergence-free.

With :math:`F(\psi)=\int\psi j_r\,dA`, the exact squared field norm
lies between

.. math::

   D = 2F(\psi_h)-\|\nabla_S\psi_h\|^2,\qquad
   U = \|b_0-\nabla_S\chi_h\|^2.

The two scalar solves respectively maximize and minimize these
expressions in the trial space. By integration by parts on the
closed sphere, :math:`U-D=\|b_0-\nabla_S\chi_h+
\hat n\times\nabla_S\psi_h\|^2`. We independently integrate the
source, both energies, and this vector difference, including their
mutual terms. In the dipole test a second, geographic harmonic
calculation bounds even its omitted multipoles by Parseval's identity.

On three IGRF spheres take four prescribed FAC profiles with longitude
orders 66, 66, 72 and 80. Maximize the bracket width :math:`(U-D)/U`
over **all linear combinations** of the four, using their full Grams:

.. csv-table:: Largest relative squared-energy bracket (%)
   :header: "Radius", "48 panels / order 80", "48 / 88", "64 / 88"

   1.12,1.5664,0.003565,0.000970
   1.27,0.7698,0.000178,0.000169
   1.45,0.1734,0.0000169,0.0000169

On the last rule the independent difference identity agrees within
:math:`6\times10^{-11}` at the finer observational quadrature (each
entry scaled by the geometric mean of the two upper self-energies).
These are numerically integrated continuum bounds for the specified
shell currents, not certified quadrature enclosures, limits on the
other 5,841 directions, or an energy test of the time-dependent model.
Download the signed energy and field-difference Grams at radii
:download:`1.12 <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-closed-shell-energy-bounds-r112-20261126.npz>`,
:download:`1.27 <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-closed-shell-energy-bounds-r127-20261126.npz>`
and :download:`1.45 <../validation/igrf_interface_transmission_2026-10-24/bisected-apex-closed-shell-energy-bounds-r145-20261126.npz>`.

Reproducing the solve
~~~~~~~~~~~~~~~~~~~~~

To repeat the 20 switch solves from the repository root with the
validation dependencies installed, no temporary field assembly or
previously solved rate is needed as initial data. The earlier trial
is read for its coordinates and comparison checks. Write the new
result separately so the reference evidence is preserved:

.. code-block:: bash

   v=docs/validation/igrf_interface_transmission_2026-10-24
   scratch=$(mktemp -d)
   PYTHONPATH=.:src:../kompe/src python "$v/apex_height_solve.py" solve "$v" "$scratch/switch" \
     --poloidal "$v/bisected-apex-poloidal-work-20261125.npz" \
     --toroidal "$v/bisected-apex-toroidal-work-20261125.npz" \
     --coordinates "$v/bisected-apex-current-differences-20261125.npz" \
     --difference-poloidal "$v/bisected-apex-difference-poloidal-20261125.npz" \
     --difference-toroidal "$v"/bisected-apex-difference-toroidal-part[0-3]-20261125.npz

On the benchmark machine this replay reproduces all 17 numerical
arrays bit for bit, including the physical rates. That establishes
reproducibility of the discrete solve, not agreement with Faraday.

To test the voltage rather than the solve, use the same three
finite circuits for both magnetic components. Each command below
remeasures the entire physical current. The panel order controls
integration, not the number of current unknowns or harmonic modes.
Continuing in the same shell:

.. code-block:: bash

   export PYTHONPATH=.:src:../kompe/src
   for q in 4 8; do
       for component in poloidal toroidal; do
           python "$v/apex_height_observation.py" "$component" "$v" "$scratch/$component-$q" \
               --paths 0 3 7 --support-order "$q"
       done
       python "$v/apex_height_observation.py" compare "$v" "$scratch/circuits-$q" \
           --solution "$scratch/switch.npz" --packets "$scratch/poloidal-$q.npz" "$scratch/toroidal-$q.npz"
   done

To reproduce the independent angular field control, only the saved
rates, physical drive vectors and native shell geometry are needed;
the raw poloidal load blocks are not required. In the same shell:

.. code-block:: bash

   python "$v/apex_height_work.py" angular-control "$v" "$scratch/switch.npz" \
       "$scratch/m80" --order 80 --drives "$v/bisected-apex-voltage-spectrum-P-20261125.npz"
   python "$v/apex_height_solve.py" compare-shell "$v" "$scratch/m80-effects" \
       --solution "$scratch/switch.npz" \
       --observations "$v/bisected-apex-common-switch-0_3_7-20261125.npz" \
       --heights "$scratch/m80.npz"

The degree-matched figure can be reproduced directly from its signed
measurements using ``plot_periodic_current_validation.py solved-field``.
To reconstruct its full native poloidal work from source integrals,
use the 383-column compact-current bank (352 apex pairs **plus** 31
longitude transfers), along with the inherited and bisected-height
banks. The original source paths, their hashes and the numerical
rules are recorded in the field-work packet. The 352-column bank
alone has the same geometry and is not the same current model.
To repeat the comparison without rebuilding the source banks:

.. code-block:: bash

   python "$v/solved_circuit_work.py" compare "$v" "$v/bisected-apex-switch-20261125.npz" \
       "$scratch/matched-work" --components \
       "$v/bisected-apex-solved-field-circuits-poloidal-20261125.npz" \
       "$v/bisected-apex-solved-field-circuits-toroidal-20261125.npz" \
       --geographic "$v/bisected-apex-complete-independent-switch-20261125.npz" \
       --controls "$v/bisected-apex-degree-matched-controls-20261125.npz"

To reproduce the **matched** current-order 64, 72 and 80 re-solves,
rebuild the toroidal work on the 191 physical shells, including all
old–old and old–new mutual terms. The poloidal work, perimeters and
independent shell-action check are saved inputs. The single shell range
below can be divided into disjoint ranges; pass all their packets to
``--toroidal``. No held-out voltage is imposed in the solve.

.. code-block:: bash

   base="$v/bisected-apex-switch-20261125.npz"
   python "$v/angular_current_switch.py" toroidal "$v" "$base" "$scratch/T-full" \
       "$v/bisected-apex-250km-longitude-work-20261126.npz" --shells 0 191 --order 80
   python "$v/apex_height_solve.py" angular-switch "$v" "$scratch/matched" \
       --solution "$base" --poloidal "$v/bisected-apex-m80-poloidal-work-20261126.npz" \
       --toroidal "$scratch/T-full.npz" --observations "$v/bisected-apex-m80-circuit-work-20261126.npz" \
       --action-check "$v/bisected-apex-medium-shell-m80-action-20261126.npz"

To repeat just the compact **magnetic field** extension, use the same
base work. The reference supplies the original current coordinates;
an independent check replays its equations on all 81 drives before
adding the field. The native radial integral may again be split into
disjoint packets; each of its 191 weights must occur exactly once.
The archived small factors can be used in place of rebuilding them.

.. code-block:: bash

   ref="$v/bisected-apex-matched-m80-switch-20261126.npz"
   python "$v/compact_field_work.py" "$v" "$scratch/field" "$ref" --order 140 --shells 0 191
   python "$v/apex_height_solve.py" angular-switch "$v" "$scratch/enriched" \
       --solution "$base" --poloidal "$v/bisected-apex-m80-poloidal-work-20261126.npz" \
       --toroidal "$scratch/T-full.npz" --observations "$v/bisected-apex-m80-circuit-work-20261126.npz" \
       --action-check "$v/bisected-apex-medium-shell-m80-action-20261126.npz" \
       --compact-field "$ref" "$scratch/field.npz"
   python "$v/apex_height_energy.py" compact-switch "$v" "$scratch/work-check" \
       --solution "$scratch/enriched.npz" --reference "$ref" --compact-work "$scratch/field.npz"

For unchanged electric work :math:`E`, the two rate matrices obey
:math:`H_0 X_0=H_1 X_1=-E`. The reduction of upper work is then
:math:`-E^T(X_0-X_1)=(W X_0)^T(W X_1)`. The audit evaluates the
left side in the physical upper-current coordinates and the right
side separately, shell by shell, using all signed mutual terms.
This identity is about the **rate at the switch**; it is not a
power balance integrated along a trajectory.

The following independent measurement uses the **same re-solved
rates**, perimeters and geographic degree 96 to compare an analytic
Green field with the radial spline trial under exactly the same FAC
source quadrature. The original solved field is the third comparison.

.. code-block:: bash

   python "$v/periodic_radial_reconstruction.py" "$v" "$scratch/matched-P96-q8" \
       --matched-source "$scratch/matched.npz" --paths 0 3 7 --source-order 8
