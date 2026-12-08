.. _inductive-gap-model:

Inductive gap model
===================

**Status:** adopted specification, 4 December 2026, revised on
7 December 2026. The physics, the linkage IVP and the representation are
frozen as of 7 December 2026; reopen them only on concrete mathematical or
numerical evidence. This page is the single statement of the model. The
upper boundary is specified in :doc:`upper_boundary`, and progress is
tracked in :doc:`inductive_gap_status`. A compact statement of the
production equations is
``docs/inductive_gap_minimal_specification_2026-12-07.md``, reviewed in
``docs/inductive_gap_review_2026-12-07.md``. The dated validation records
are kept in the archive section of this documentation.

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
* A field-aligned sheet current is permitted, and it is needed: the
  instantaneous rate has a separatrix sheet whenever the drive is curved at
  the grazing circle (axisymmetric check under "Electric (dual) solve").
* These separatrix structures, and for :math:`m\ge1` a logarithmically
  concentrated current layer next to the separatrix, are artefacts of the
  sharp interface: with the exterior frozen while the gap responds,
  ideality at the grazing curve falls on the gap alone. They are not
  physical currents and are not resolved in production, which uses one
  polynomial interval per cap; that resolution is part of the
  approximation. Refining changes steady, current-driven, wind-driven and
  :math:`m=0` responses by at most about 10 % away from the footprint, and
  inductive responses to :math:`m\ge1` external field changes by more. With
  jointly constructed exterior data (data rule 5) the coarse levels match an
  extended-domain reference to about 2 % after an external jump
  (:doc:`upper_boundary`, "Separatrix layer"; minimal specification,
  B.10–B.13).

What the model adds, physically
-------------------------------

**Ribbon induction.** Take a loop made of two field lines joined by arcs on
the boundaries. Because the field-line legs carry no voltage, the rate of
change of magnetic flux through the loop equals minus the sum of the arc
voltages. This is the paper's Eq. (27):

* In steady state the flux is constant, and the paper's mapping, Eq. (29),
  is recovered.
* In general, conjugate potentials differ by the inductive voltage.
* The paper's mapping of the full electric field is therefore exact only
  if the flux through every closed-field-line ribbon is constant. On a
  dipole this holds automatically for the induced field under
  hemispherically symmetric conditions and for :math:`m=0`, but not in
  general. ``experiments/gap/published_mapping_faraday.py`` gives an exact
  solution of the paper's equations (no field-aligned current, winds that
  make :math:`\mathbf E` vanish in the coupled band, an :math:`m=1` induced
  change in one polar cap) in which closed ribbons change their flux at up
  to 52 V for a 10 nT/min change, while the mapped field has zero EMF
  around them (review, seventh round).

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
Each test field is a circuit, and the weak equation is Faraday's law for
it: the rate of change of its flux linkage is balanced by its boundary
voltages.

**Finite system.** Integrate the magnetic linkage :math:`p=Hy+Fe`
(:doc:`upper_boundary`, "Time handling"):

.. math::

   \frac{d}{dt}\big(Hy+Fe\big)=s-D\,y .

* **State** :math:`y`:

  * field-aligned current amplitudes, parametrized by the ionospheric
    footprints of their field-line segments (closed band, northern cap,
    southern cap) and mapped along field lines with the existing tracing;
  * separatrix sheet amplitudes, which are required (see the axisymmetric
    check below);
  * the ionospheric induced field.

  There are no independent upper normal-field coordinates.
* :math:`H` is the magnetic energy over all space, including every cross
  term. Current fields have no image at :math:`R_M`, and their poloidal
  parts decay freely outward.
* :math:`D` is the ionospheric Pedersen/Hall work plus the Alfvén load at
  :math:`R_M`.
* :math:`F` couples the state to MAGE's external field :math:`e`;
  :math:`s` is the drive from MAGE's incoming datum :math:`g_M` and the
  winds. All inputs are held constant between samples, and :math:`p` is
  continuous at every sample.

**Representation.** Different quantities use different representations,
and no general field-line coordinate system is introduced in the gap.

* **Magnetic fields** (:math:`H`, :math:`F`, the ionospheric and upper
  sheets): the existing spherical-harmonic operators.
* **FAC amplitudes:** functions on the ionospheric footprints, mapped along
  field lines by the existing tracing. Some field-line parametrization is
  unavoidable here, because :math:`\alpha` is constant along each segment.
  On the caps the amplitude must include the rim-singular family
  :math:`\alpha\propto1/\tau`, where :math:`\tau` is the cosine of the
  line's crossing of :math:`R_M`. The exact switch rate has this behaviour
  next to the separatrix; without it, the separatrix sheet amplitude
  converges only to a few per cent.
* **Upper load:** pulled back to the footprint caps with the same mapping,
  with polynomials in :math:`\tau` on each branch. On a dipole,
  constrained spherical harmonics with one kink function per azimuthal
  order serve as an independent check (:doc:`upper_boundary`, "Weak form
  and state").
* **Dual** (verification only): :math:`\mathbf E=\mathbf B_0\times\mathbf u`,
  with the drift :math:`\mathbf u` in the existing representation (see
  "Electric (dual) solve").

**Steady state.** The steady problem :math:`Dy=s` does not involve
:math:`H`. It reduces to the paper's electrostatic mapping on closed lines,
loaded by the Alfvén conductance on upper-connected lines.

Electric (dual) solve
---------------------

The instantaneous rate has a second variational statement, in terms of the
electric field. It is independent of the magnetic discretization, bounds
its error, and supplies validation test 3.

**Rate problem.** Write
:math:`(\mathbf u,\mathbf v)_H=\mu_0^{-1}\int\mathbf u\cdot\mathbf v\,dV`
over all space, and let :math:`\mathcal A` be the admissible fields of the
weak form. With the state and the held inputs given, the rate
:math:`\dot{\mathbf b}\in\mathcal A` satisfies

.. math::

   (\mathbf v,\dot{\mathbf b})_H=\ell(\mathbf v)\equiv
   -\int_{R_I}\mathbf K_v\cdot\mathbf E_I\,dS
   -\int_{R_M}j_{r,v}\,\Phi_M\,dS
   \qquad\text{for all }\mathbf v\in\mathcal A,

with :math:`\mathbf E_I=R\mathbf K+\mathbf E_{\rm wind}` and
:math:`\Phi_M=\Phi_{\rm MAGE}+R_A(j_r-j_{r,\rm MAGE})`, both known from
the state. In the switch test only :math:`\delta\Phi_{\rm MAGE}` is
nonzero.

**Dual set.** :math:`\mathcal D` contains every
:math:`\mathbf d=-\nabla\times\mathbf E` for which the electric field
:math:`\mathbf E` has continuous tangential components and

* is ideal in the gap, :math:`\mathbf E\cdot\mathbf B_0=0`;
* matches the sheet, :math:`\mathbf E_t=\mathbf E_I` on :math:`R_I`;
* has the prescribed surface-gradient part on :math:`R_M`,
  :math:`\nabla_S\cdot\mathbf E_t=-\nabla_S^2\Phi_M`, with its rotational
  part free;
* is otherwise free below :math:`R_I` and above :math:`R_M`.

Every :math:`\mathbf d\in\mathcal D` satisfies
:math:`(\mathbf v,\mathbf d)_H=\ell(\mathbf v)` for all
:math:`\mathbf v\in\mathcal A`. Integrating by parts:

* the gap volume work vanishes, because :math:`\mathbf E\perp\mathbf B_0`
  and the test current is parallel to :math:`\mathbf B_0`;
* the work on the ionospheric sheet is
  :math:`-\int\mathbf K_v\cdot\mathbf E_I\,dS`;
* on :math:`R_M` only the gradient part of :math:`\mathbf E_t` does work on
  the curl-free closure sheet, which gives
  :math:`-\int j_{r,v}\Phi_M\,dS`.

Conversely, a field orthogonal to :math:`\mathcal A` is the curl of such an
electric field with zero data. Write it as any curl, then fix the gauge by
integrating along field lines from :math:`R_I`; the orthogonality
conditions make the result consistent at the far ends. So
:math:`\mathcal D` is a translate of :math:`\mathcal A^\perp`.

**Bounds.** This is the hypercircle of Prager and Synge (1947), the
magnetic counterpart of the dual energy bounds on inductance (Hammond and
Penman, 1976). Norms are :math:`\|\mathbf u\|^2=(\mathbf u,\mathbf u)_H`.

* The exact rate is the only field in both :math:`\mathcal A` and
  :math:`\mathcal D`. It is the element of :math:`\mathcal D` with least
  energy.
* For any :math:`\mathbf b_h\in\mathcal A` and
  :math:`\mathbf d_h\in\mathcal D`,

  .. math::

     \|\dot{\mathbf b}-\mathbf b_h\|^2+\|\dot{\mathbf b}-\mathbf d_h\|^2
     =\|\mathbf b_h-\mathbf d_h\|^2 .

* Take :math:`\mathbf b_h` as the Galerkin solution on a subspace
  :math:`\mathcal A_h`, and :math:`\mathbf d_h` as the least-energy element
  of an affine subset :math:`\mathcal D_h\subset\mathcal D`. Then
  :math:`\|\mathbf b_h\|\le\|\dot{\mathbf b}\|\le\|\mathbf d_h\|` and
  :math:`\|\mathbf b_h-\mathbf d_h\|^2=\|\mathbf d_h\|^2-\|\mathbf b_h\|^2`.
  Under nested refinement the primal energy rises and the dual energy
  falls.
* In the switch test every dual element gives exactly zero voltage on every
  loop of closed field lines and ionospheric arcs (Stokes' theorem).
* **Loop bound.** Let :math:`\mathbf b_c` be the field of unit current
  around such a loop, with a finite cross-section (a filament has infinite
  self-energy). The loop's flux rate is
  :math:`V_c(\mathbf u)=(\mathbf b_c,\mathbf u)_H`, and

  .. math::

     |V_c(\mathbf b_h)|\le\|(I-\Pi_h)\mathbf b_c\|\,\|\mathbf b_h-\mathbf d_h\|,

  where :math:`\Pi_h` is the :math:`H`-projection onto
  :math:`\mathcal A_h`. A loop that lies in :math:`\mathcal A_h` must give
  exactly zero; any other value is an assembly error.

**Reduced problem.** Below :math:`R_I` and above :math:`R_M` the
least-energy continuation is a potential field (regular below, decaying
above) whose normal component on the sphere is
:math:`-\operatorname{curl}_S\mathbf E_t`. The dual solve is therefore to
minimize

.. math::

   J(\mathbf E)=\frac{1}{2\mu_0}\int_{\rm gap}|\nabla\times\mathbf E|^2\,dV
   +\frac{R_M^3}{2\mu_0}\sum_{\ell m}
   \frac{|(\operatorname{curl}_S\mathbf E_t)_{\ell m}|^2\,\|Y_{\ell m}\|^2}{\ell+1}

over ideal fields in the gap with the two boundary conditions above;
:math:`J=\tfrac12\|\mathbf d\|^2`. The field below :math:`R_I` adds the
fixed energy
:math:`(R_I^3/2\mu_0)\sum|(\operatorname{curl}_S\mathbf E_I)_{\ell m}|^2\|Y_{\ell m}\|^2/\ell`,
which is zero in the switch test.

**Coherence.** The Euler–Lagrange equations of :math:`J` are the primal
admissibility conditions:

* the current of the dual rate is field-aligned in the gap;
* on :math:`R_M` it closes through a curl-free sheet, whose potential is
  the Lagrange multiplier of the gradient-part condition;
* there is no current below :math:`R_I` or above :math:`R_M`.

The least-energy dual element is therefore the rate itself, not merely a
bound on it.

**The jump has the same dual.** The pre-shielding response
:math:`s(\Delta e)` (:doc:`upper_boundary`, "Time handling") is the
least-energy element of a set of the same kind, written for the impulse
:math:`\boldsymbol{\mathcal E}=\int\mathbf E\,dt` across the jump.

* Finite fields do no work in zero time, so
  :math:`\boldsymbol{\mathcal E}_t=0` on :math:`R_I`, and the gradient part
  of :math:`\boldsymbol{\mathcal E}_t` on :math:`R_M` is zero.
* Below :math:`R_M`, PynaMIT's field change is
  :math:`-\nabla\times\boldsymbol{\mathcal E}` minus MAGE's external jump.
  Above, it is the decaying field with normal component
  :math:`-\operatorname{curl}_S\boldsymbol{\mathcal E}_t-\Delta b_{r,\rm ext}`.
* Integrating by parts gives exactly :math:`-f^{\rm ext}_v(\Delta e)`,
  including its factor :math:`(2\ell+1)/(\ell+1)`.
* **Shielding is a projection.** Let :math:`\mathbf h` be the external
  increment continued as the field of a sheet on :math:`R_M` (interior
  potential inside, decaying outside). Then
  :math:`(\mathbf v,\mathbf h)_H=f^{\rm ext}_v`, the self-field jump is
  :math:`\Delta\mathbf b=-P_{\mathcal A}\mathbf h`, and the total jump
  :math:`(I-P_{\mathcal A})\mathbf h` is orthogonal to the admissible
  space. The model shields exactly the part of the external change that
  its currents can represent, and the normal flux through :math:`R_I` is
  frozen.
* **The jump dual minimizes** :math:`\tfrac12\|\mathbf h-\mathbf d\|^2`,
  not :math:`\tfrac12\|\mathbf d\|^2`, which would give :math:`\mathbf d=0`
  under the homogeneous impulse conditions. Then
  :math:`\tfrac12\|P_{\mathcal A_h}\mathbf h\|^2\le\tfrac12\|P_{\mathcal A}\mathbf h\|^2\le\tfrac12\|\mathbf h-\mathbf d\|^2`.
  On the dipole reference the axisymmetric case is exact, and harmonics
  that do not load the grazing observer are certified to
  :math:`10^{-6}` (minimal specification, Appendix B.7).

One dual code therefore checks :math:`H`, the boundary work terms and
:math:`F`.

**Discretization.** The dual is a verification tool and needs no
field-line coordinate system.

* **Ideal fields:** write :math:`\mathbf E=\mathbf B_0\times\mathbf u`,
  with the drift :math:`\mathbf u` in the existing spherical-harmonic and
  radial representation.

  * :math:`\mathbf E\cdot\mathbf B_0=0` then holds exactly, and no
    generality is lost: :math:`\mathbf u=\mathbf E\times\mathbf B_0/|\mathbf B_0|^2`
    represents any ideal field.
  * For bounded :math:`\mathbf u`, :math:`\mathbf t\cdot\mathbf E_t=O(C)`
    at grazing holds automatically, so every trial element is grazing
    compatible.
  * The curl is the ideal induction term,
    :math:`-\nabla\times\mathbf E=\nabla\times(\mathbf u\times\mathbf B_0)`.
  * **Parallel nullspace.** :math:`\mathbf u\mapsto\mathbf u+f\mathbf B_0`
    leaves :math:`\mathbf E` unchanged. Remove it with a penalty on
    :math:`\int(\mathbf u\cdot\mathbf B_0)^2dV`, which does not change
    :math:`\mathbf E`, or with a minimum-norm solve, and report the
    conditioning.
  * **Completeness is not automatic.** Pointwise ideality does not show
    that the discrete space can approximate every admissible ideal field
    while meeting the traces. Verify it by convergence to the exact
    references, including the separatrix-sheet case, with and without the
    jump functions.

* **Separatrix:** a separatrix sheet current corresponds to a jump of the
  drift across the separatrix surface. Add jump functions that use the
  existing classification of field lines as closed or upper-connected.
* **Traces:** the bounds need :math:`\mathbf d_h\in\mathcal D` exactly.
  Satisfy both trace conditions exactly: lift the data (:math:`\mathbf E_I`
  on :math:`R_I`; :math:`-\nabla_S\Phi_M` and each rotational basis
  function :math:`\mathbf n\times\nabla_S\Psi_k` on :math:`R_M`) into the
  gap with radial cutoffs, and add interior functions with zero traces.
* **Field-line components** (analysis only): the same field is
  :math:`\mathbf E=e_1\nabla q_1+e_2\nabla q_2` with field-line labels
  :math:`(q_1,q_2)`; for a dipole :math:`q_1=r/\sin^2\theta` and
  :math:`q_2=\varphi`.

  * Variation along field lines gives the shear (current-carrying) part
    of the rate; variation across them gives the compressional part.
  * At the separatrix :math:`e_2` is continuous and :math:`e_1` may jump.
  * On a dipole this form has no nullspace, and :math:`\mathbf E` is in
    :math:`H(\mathrm{curl})` exactly when :math:`e_1` is continuous along
    field lines and :math:`e_2` is continuous in the meridional plane. The
    dipole verification dual (``experiments/gap/electric_dual.py``) uses it
    for two families that change no trace:

    * jump functions :math:`h\nabla q_1`, with :math:`h=0` on both spheres
      and independent on the two sides of the separatrix;
    * bubbles :math:`b\nabla q_2`, with :math:`b=0` on both spheres and on
      the separatrix, so that :math:`e_2` stays continuous but may kink.

    This is a verification device, not the production representation.
* **Grazing circle.** On :math:`R_M`, ideality gives
  :math:`\mathbf t\cdot\mathbf E_t=-cE_r`, for the total trace (gradient
  and rotational parts together).

  * A trace with :math:`\mathbf t\cdot\mathbf E_t\ne0` at :math:`C=0`
    makes :math:`e_1` diverge like :math:`1/C` at the crossings. Along each
    line :math:`e_1` must reach its regular value on :math:`R_I`, so the
    rate energy diverges logarithmically.
  * Finite-energy dual elements, and the exact rate when its energy is
    finite, therefore satisfy :math:`\mathbf t\cdot\mathbf E_t=0` at
    :math:`C=0`. Build this into the rotational trial functions.
  * Locally, a singular curl-free ideal gradient can match an incompatible
    upper trace with zero rate (minimal specification, Appendix A). In the
    global problem it cannot: it is constant along field lines and would
    be singular at the footprints, where the trace is regular. Grazing
    incompatibility therefore always shows up in the rate energy, though
    only logarithmically. Monitor the dual's electric :math:`L^2` norm as
    a redundant check.
  * The converse fails: a magnetic primal energy that creeps up
    logarithmically does not show incompatibility. On a dipole
    (:math:`m=1`) the primal energy approaches its finite limit only like
    :math:`U^\ast-D/(\log(1/\tau_{\min})+c_0)`, :math:`c_0\approx10.5`,
    which is almost linear in :math:`\log(1/h)` over any practical range.
    Decide finiteness with the dual bound.
  * For compatible data the weak primal rate should satisfy the condition
    by itself (minimal specification, Appendix B.1). The grazing observer
    tests this; it is never imposed. On the dipole reference the tested
    primal spaces satisfy it only in the limit: the residual trace decays
    at the same logarithmic rate as the energy deficit (minimal
    specification, Appendix B.5).
  * **Mode-wise observer bound.** For one azimuthal order the observer
    :math:`G q=\partial_\varphi(-\Delta_S)^{-1}q` at the grazing circle is
    bounded in the all-space energy norm. The decaying continuation alone
    gives :math:`|Gq|\le C_m\|\mathbf r\|_H`, with
    :math:`C_m^2=\mu_0R_Mm^2\sum_\ell|Y_{\ell m}(\pi/2)|^2/(\ell^2(\ell+1))`.
    With the hypercircle this certifies the exact grazing residual from any
    primal–dual pair (minimal specification, Appendix B.6). :math:`C_m`
    does not decay with :math:`m`, so there is no such bound for general
    three-dimensional fields.
* For a dipole, the switch test separates into azimuthal modes in both
  primal and dual: one two-dimensional problem in :math:`(r,\theta)` per
  :math:`m`.

**Axisymmetric check: dipole,** :math:`m=0`. The switch rate is known in
closed form (``experiments/gap/axisymmetric_switch.py``).

* Each upper-connected flux shell is a coaxial line. Faraday's law on the
  meridional loop between two neighbouring upper-connected field lines
  gives the rate of the current the shell encloses: the legs carry no
  voltage, the ionospheric arc is unchanged, and the arc on :math:`R_M`
  carries the potential step.
* The dual solve gives the same rate, line by line. Closed shells get no
  rate.
* Let :math:`\theta` be the colatitude where a line crosses :math:`R_M`
  (northern hemisphere) and :math:`\theta_I` that of its footpoint. Then

  .. math::

     \rho\,\partial_tb_\varphi=\frac{e_M}{\cos\theta_I-\cos\theta},\qquad
     e_M=\frac{\partial_\theta\delta\Phi_{\rm MAGE}\,\sin^3\theta}
              {2R_M\cos\theta},

  and the energy of the rate, :math:`(2\mu_0)^{-1}\int|\partial_t\mathbf b|^2dV`,
  is

  .. math::

     U=\frac{\pi}{2\mu_0R_M}\int_0^{\pi/2}
     \frac{(\partial_\theta\delta\Phi_{\rm MAGE})^2\sin^3\theta}
          {\cos\theta\,(\cos\theta_I-\cos\theta)}\,d\theta .

* This one-dimensional integral and a volume quadrature of the rate field
  agree to :math:`10^{-11}`.
* **Admissible drives.** If :math:`\partial_\theta\delta\Phi_{\rm MAGE}\ne0`
  at the grazing circle, :math:`U` grows like :math:`\log(1/h)` with
  resolution :math:`h`.

  * For :math:`\delta\Phi_{\rm MAGE}=1\,{\rm kV}\cos\theta` it grows by
    :math:`5.31\times10^5` J s\ :sup:`-2` per decade, as predicted.
  * Such a drive takes different values at the two crossings of each
    short exterior loop, which an ideal exterior forbids.
  * For a dipole, the analysis indicates that the switch rate has finite
    energy exactly when the azimuthal mean of
    :math:`\partial_\theta\delta\Phi_{\rm MAGE}` vanishes on the grazing
    circle: the rotational trace can cancel the rest. For smooth
    :math:`m=1` drives this is confirmed: the dual bounds are finite and
    sharp, and the extrapolated total trace vanishes at the grazing
    circle (status page, stage A).
  * The steady state has no rotational trace. It needs
    :math:`\partial_\theta\delta\Phi_{\rm MAGE}=0` pointwise on the grazing
    circle, which is the production requirement (:doc:`upper_boundary`,
    "Weak form and state").
  * For IGRF, use drives supported away from the grazing curve.

* **Separatrix sheet.** Suppose
  :math:`\partial_\theta\delta\Phi_{\rm MAGE}=0` but
  :math:`\partial_\theta^2\delta\Phi_{\rm MAGE}\ne0` at the grazing circle
  (:math:`1\,{\rm kV}\cos^2\theta`). The upper shells next to the
  separatrix then carry a finite current rate, and the closed shells none.
  The rate has a sheet current on the separatrix (923 A/s here), and the
  primal space needs the separatrix sheet functions.

Validity diagnostics
--------------------

These are reported with every application. They are not gates.

* **Gap inertia.** The model keeps the inductance of the gap and neglects
  the inertia of its plasma. On a field line of length :math:`\ell`, let
  :math:`\Sigma_{A,\rm rms}` be the RMS of the Alfvén conductance
  :math:`1/(\mu_0v_A)` along the line. Both effects enter at first order in
  frequency, and their ratio decides whether the inductive correction is
  reliable.

  * **Current at the driven end** (for example a wind-driven ionosphere).
    The inertia opposes the inductance. Let :math:`\Sigma_{\rm far}` be the
    conductance at the other end: :math:`\Sigma_P` of the conjugate
    ionosphere, or the Alfvén conductance at :math:`R_M`. With
    :math:`\epsilon_{\rm drive}=(\Sigma_{A,\rm rms}/\Sigma_{\rm far})^2`,
    the inductive gap improves on electrostatic mapping there only if
    :math:`\epsilon_{\rm drive}<1/2`.
  * **Current at the far end** (the conjugate ionosphere, or the
    ionosphere when the wave comes from MAGE). The two effects add. With
    :math:`\epsilon_{\rm far}=\Sigma_{A,\rm rms}^2/(\Sigma_{\rm near}\Sigma_{\rm far})`,
    the inductive gap always improves on electrostatic mapping to first
    order, and it is accurate when :math:`\epsilon_{\rm far}\ll1`.
  * The correction matters when the period is not long compared with
    :math:`\tau_L=\mu_0\ell/(\Sigma_{\rm near}^{-1}+\Sigma_{\rm far}^{-1})`.
  * In three dimensions, :math:`\epsilon_{\rm drive}` is the ratio
    :math:`W_E/W_B` of the polarization (E×B kinetic) energy to the
    magnetic energy of the quasi-static solution.
  * A one-dimensional study (:doc:`inductive_gap_status`) finds the
    inductive gap a controlled improvement on closed lines by day and for
    currents driven from MAGE, but not for ionospheric drives on
    upper-connected lines.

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
   * The rate then solves :math:`H\,\delta\dot y=\delta s`, with
     :math:`\delta s_v=-\int_{R_M}j_{r,v}\,\delta\Phi_{\rm MAGE}\,dS`.
   * Every loop made of two closed field lines and ionospheric arcs must
     carry zero voltage, because the ionospheric electric field cannot
     change at that instant.
   * The test isolates :math:`H` and needs no time integration.
   * Start from the exact axisymmetric dipole references (above), then
     :math:`m=1,2`.

3. **Independent electric (dual) solve** (section above). The difference
   between the primal and dual energies bounds the error of both rates
   and of every closed-loop voltage. Monitor the dual's electric
   :math:`L^2` norm alongside. First establish the dual's completeness on
   the exact axisymmetric references, including the separatrix-sheet case.
4. **Grazing.**

   * The observer unit tests and the local controls of the minimal
     specification (Appendix A) passed on 7 December 2026
     (``experiments/gap/grazing_checks.py``).
   * On the actual operators, the total trace
     :math:`\partial_\theta\Phi_M+\partial_\varphi\Psi_M` must tend to
     zero on the dipole grazing circle under refinement, for
     :math:`m=1,2` switches and external jumps (the integrated impulse at
     jumps).

5. **One trajectory.** On the same saved history, check independently:

   * ribbon induction;
   * both boundaries;
   * volume and sheet currents;
   * the full magnetic energy, including cross terms.

6. **Convergence** under nested refinement, as defined in the acceptance
   contract below. Measure errors against the inductive correction (the
   difference between the inductive and the electrostatic response), not
   against the total response.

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
