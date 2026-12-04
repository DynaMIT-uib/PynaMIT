.. _inductive-gap-model:

Inductive gap model
===================

**Status:** adopted specification, 4 December 2026. This page is the
single statement of the model. The upper boundary is specified in
:doc:`upper_boundary`, and progress is tracked in :doc:`inductive_gap_status`.
The dated validation records are kept in the archive section of this
documentation.

Purpose
-------

The model extends the global inductive ionosphere of Laundal et al. (2025)
upward through the *gap* between the ionosphere and the inner boundary of a
global magnetosphere model (MAGE). The paper assumes that field-aligned
currents map instantly through the gap. It obtains the interhemispheric
electric-field mapping (its Eq. 29) by neglecting the change of magnetic
flux through field-line loops in its Eq. (27).

This model keeps that flux term. The magnetic field in the gap is part of
the evolving state and changes only by Faraday's law. Everything else in
the paper's ionosphere is unchanged.

Domains and responsibilities
----------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 30 48

   * - Region
     - Owner
     - Contents
   * - :math:`r>R_M`
     - MAGE
     - Plasma, field-line connectivity, wave propagation and reflection, all
       currents flowing there.
   * - :math:`R_I<r<R_M` (gap)
     - PynaMIT
     - Force-free, ideal, inductive magnetic field of field-aligned currents.
   * - :math:`r=R_I`
     - PynaMIT
     - Thin conducting sheet with Pedersen and Hall conductances and winds
       (the paper's ionosphere).
   * - :math:`r<R_I`
     - PynaMIT
     - Potential field; no ground induction.

The interface at :math:`r=R_M` follows one rule: MAGE supplies what comes in
from above, and PynaMIT determines what goes out from below
(:doc:`upper_boundary`).

Assumptions
-----------

* Fixed background field :math:`\mathbf B_0` (IGRF; a dipole in
  calibration runs), with linear perturbations :math:`\mathbf b`.
* Magnetoquasistatic and quasi-neutral. Displacement current is neglected,
  so the current is divergence-free and no charge accumulates. Faraday
  induction is retained.
* **Ideal gap:** :math:`\mathbf E\cdot\mathbf B_0=0`. Electrons are mobile
  enough along the field to remove any parallel electric field.
* **Force-free and inertia-free gap:** the perturbation current is
  field-aligned, and plasma mass and pressure in the gap are neglected.
* Thin-sheet ionosphere, as in the paper: height-integrated conductances,
  and inertia neglected because collisions dominate.
* No currents below the ionosphere.

Equations
---------

**Gap** (away from any separatrix sheet):

.. math::

   \nabla\cdot\mathbf b=0,\qquad
   \nabla\times\mathbf b=\mu_0\alpha\mathbf B_0,\qquad
   \mathbf B_0\cdot\nabla\alpha=0,\qquad
   \mathbf E\cdot\mathbf B_0=0,\qquad
   \partial_t\mathbf b=-\nabla\times\mathbf E .

* :math:`\alpha` is constant on each connected field-line segment.
* A *closed* field line, with both ends on the ionosphere, is one segment.
  Current therefore leaves one hemisphere and enters the other.
* A field line that reaches :math:`R_M` (an *upper-connected* line) has
  separate northern and southern segments.
* :math:`\mathbf E` is not a state variable; it follows from ideality and
  Faraday's law.

**Ionosphere** (the paper's Eqs. 5, 7 and 10):

.. math::

   \mathbf K=\frac{1}{\mu_0}\hat{\mathbf r}\times(\mathbf b^+-\mathbf b^-),\qquad
   \mathbf E_t=R\,\mathbf K+\mathbf E_{\rm wind},\qquad
   \partial_t b_r=-\operatorname{curl}_S\mathbf E_t ,

where :math:`R` contains the Pedersen and Hall resistances. Below the sheet
the field is a regular potential field.

**Upper boundary.** This is the two-channel boundary of :doc:`upper_boundary`:

* potential field: a Gauss split, with MAGE's external part prescribed and
  PynaMIT's internal part stored above :math:`R_M`;
* field-aligned current: an Alfvén conductance tensor, with MAGE's incoming
  characteristic prescribed and PynaMIT's outgoing part radiated.

**Separatrix.** Field lines whose apex lies on :math:`R_M` separate closed
from upper-connected lines. For :math:`R_M\approx1.5\,R_E` the footprint is
near 34.5° magnetic latitude.

* Across the separatrix, :math:`\mathbf n\cdot[\mathbf b]=0` and
  :math:`\mathbf n\times[\mathbf E]=0`.
* A field-aligned sheet current is permitted.
* With the adopted upper boundary it may be unnecessary. That is tested
  first; see :doc:`inductive_gap_status`.

What the model adds, physically
-------------------------------

**Ribbon induction.** Take a loop made of two field lines joined by arcs on
the boundaries. Because the field-line legs carry no voltage, the rate of
change of magnetic flux through the loop equals minus the sum of the arc
voltages. This is the paper's Eq. (27):

* In steady state the flux is constant, and the paper's mapping, Eq. (29),
  is recovered.
* In general, conjugate potentials differ by the inductive voltage.

**Magnetic inertia.** The field of the field-aligned currents in the gap
stores energy, and changing it requires a voltage around the circuit.

* Fast electrons enforce :math:`E_\parallel=0` and instant current
  continuity. Both are already assumed above.
* They do not remove this inductance. The field line is effectively a
  perfect conductor, and a perfect conductor still has inductance.

**Interhemispheric coupling comes for free.**

* On closed lines, current continuity and the inductive potential mapping
  follow from the gap equations, so no separate constraint operator is
  needed.
* The latitude separating interhemispheric coupling from prescribed
  coupling is the separatrix footprint, set by :math:`R_M`.

Energy
------

For the homogeneous problem (no MAGE data, no winds) the total magnetic
energy of PynaMIT's fields obeys

.. math::

   \frac{d}{dt}\big(U_{\rm below}+U_{\rm gap}+U_{\rm ext}\big)
   =-\int_{R_I}\eta_P|P_\perp\mathbf K|^2\,dS
    -\int_{R_M}\nabla_S\Phi\cdot\Sigma_A\nabla_S\Phi\,dS\;\le 0 .

* :math:`U_{\rm ext}` is the energy of PynaMIT's internal field above
  :math:`R_M`.
* The Hall terms cancel.
* The model can only dissipate, store or radiate energy. With drives, the
  work done by MAGE's incoming data and by the winds is added.

Weak form and discretization
----------------------------

**Test fields.** These are fields of exactly field-aligned test currents
in the gap, closed through the ionosphere and through a curl-free sheet at
:math:`R_M`, together with the ionospheric equivalent-current fields.
Pairing Faraday's law with each test field makes the volume work vanish,
because :math:`\mathbf E\perp\mathbf B_0` while the test current is
parallel to :math:`\mathbf B_0`. What remains is boundary work at
:math:`R_I` and :math:`R_M` (:doc:`upper_boundary`, "Weak form and state").

**Finite system.** With the pre-shielded external field
(:doc:`upper_boundary`, "Time handling"):

.. math::

   H\dot y=-D\,y-f(t).

* **State** :math:`y`:

  * field-aligned current amplitudes on field-line segments, which
    represent the field of these currents in the gap (labelled by apex
    height and apex longitude);
  * separatrix sheet amplitudes, if needed;
  * the ionospheric induced field.

  There are no independent upper normal-field coordinates.
* :math:`H` is the magnetic energy over all space, including every cross
  term. Current fields have no image at :math:`R_M`, and their poloidal
  parts decay freely outward.
* :math:`D` is the ionospheric Pedersen/Hall work plus the Alfvén load at
  :math:`R_M`.
* :math:`f` is the drive: MAGE's two channels and the winds. All inputs are
  held constant between samples.

**Steady state.** The steady problem :math:`Dy=-f` does not involve
:math:`H`. It reduces to the paper's electrostatic mapping on closed lines,
loaded by the Alfvén conductance on upper-connected lines.

Validity diagnostics
--------------------

These are reported with every application. They are not gates.

* **Gap inertia.** :math:`\epsilon_{\rm gap}=W_E/W_B` is the ratio of the
  polarization (E×B kinetic) energy to the magnetic energy of the
  quasi-static solution. It needs a density model.

  * The inductive correction to electrostatic mapping is reliable when
    :math:`\epsilon_{\rm gap}\ll1`. It improves on electrostatic mapping
    only if :math:`\epsilon_{\rm gap}<1/2`.
  * On closed lines this means a Pedersen conductance well above the
    Alfvén conductance. On upper-connected lines the inductive effect lasts
    about one Alfvén transit time.

* **Exterior slowness.** :math:`p/(v_AK)\ll1` is required for the
  upper-boundary stand-ins.

Validation tests
----------------

1. **Steady mapping.** The steady solution must agree with an independently
   computed field-line-constant potential on fixed ribbons and loops.
   This passed at the microvolt level with the previous upper law. It must
   be repeated with the adopted boundary.
2. **Switch test (instantaneous rate).**

   * Step MAGE's current-channel potential :math:`\Phi_{\rm MAGE}` at one
     instant, with everything else continuous.
   * The rate then solves :math:`H\,\delta\dot y=-\delta f`, with
     :math:`\delta f_v=\int_{R_M}j_{r,v}\,\delta\Phi_{\rm MAGE}\,dS`.
   * Every loop made of two closed field lines and ionospheric arcs must
     carry zero voltage, because the ionospheric electric field cannot
     change at that instant.
   * The test isolates :math:`H` and needs no time integration.

3. **Independent electric (dual) solve.** Compute the same instantaneous
   rate as the curl of an ideal electric field of minimum energy. The
   difference between the two energies bounds the error of both solutions
   and of every closed-loop voltage. Write this test down with the adopted
   boundary before use.
4. **One trajectory.** On the same saved history, check independently:

   * ribbon induction;
   * both boundaries;
   * volume and sheet currents;
   * the full magnetic energy, including cross terms.

5. **Convergence** under nested refinement, as defined in the acceptance
   contract below.

Acceptance contract
-------------------

* **Scale per family of loops.** :math:`S` is the RMS over the family of
  the larger of the poloidal and toroidal flux-rate contributions.
* **Residual.**

  * RMS at most 0.1 % of :math:`S` per family;
  * worst loop at most 0.3 %;
  * observer and quadrature uncertainty at most 0.01 %.

* **Convergence evidence.**

  * At least three nested levels.
  * Monotone energies, with geometrically shrinking increments.
  * Loop voltages within their computed bounds.
  * A consistent fitted rate.

* **Formulation failure.** Declare a formulation failure if, over two
  consecutive levels, all of the following hold:

  * the energies have converged;
  * represented-loop errors are below 10 % of the residual;
  * the residual or the dual gap plateaus above budget.

  The interface and boundary equations are then reopened, using the dual
  solution to locate the defect.

Not in the model
----------------

* plasma inertia and pressure in the gap;
* displacement current;
* :math:`\mathbf j_0\times\mathbf b` from a current-carrying background;
* a time-varying background;
* ground induction;
* a three-dimensional ionosphere (for example the equatorial electrojet);
* remote return of outgoing waves in one-way coupling.
