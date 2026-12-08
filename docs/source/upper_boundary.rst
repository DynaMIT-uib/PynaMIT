.. _upper-boundary:

Upper boundary and coupling to MAGE
===================================

**Status:** specification adopted 4 December 2026 for the inductive-gap
model, revised 7 December 2026. It replaces the full tangential impedance
used in the validation experiments (:doc:`boundary_response`).
Implementation and verification are pending; the required checks are
listed at the end of this page.

The 7 December revision adds linkage time integration, a single incoming
datum, the load pulled back to the ionospheric footprints, and the grazing
admissibility conditions (``docs/inductive_gap_review_2026-12-07.md``). The
explicit trace relations at :math:`R_M` (Gauss relation, Poynting
identity) are in ``docs/inductive_gap_minimal_specification_2026-12-07.md``.

The gap and ionosphere follow Laundal et al. (2025), with the field-line
ribbon flux of their Eq. (27) retained (:doc:`inductive_gap_model`). This
page fixes only what happens at the upper sphere :math:`r=R_M`, MAGE's inner
boundary.

Principle
---------

**MAGE supplies what comes in from above; PynaMIT determines what goes
out from below.**

* MAGE owns everything above :math:`R_M`: plasma, field-line connectivity,
  wave propagation and reflection, and all currents flowing there.
* PynaMIT owns everything below :math:`R_M`: the inductive gap, the thin
  ionospheric sheet and the potential field below it.
* At :math:`R_M` the perturbation field is split into two independent
  channels. In each, MAGE prescribes the incoming part and PynaMIT
  determines the outgoing part.
* In one-way coupling the outgoing part meets a stand-in for MAGE's
  response:

  * in the current channel it is radiated;
  * in the potential channel it is stored locally, and that energy can
    flow back into the gap.

* Nothing is returned by the region above :math:`R_M`.

The stand-ins depend only on data on the sphere :math:`R_M`, though they
are nonlocal on it (a Dirichlet-to-Neumann map and an Alfvén resistance
operator). PynaMIT computes the magnetic field of currents below
:math:`R_M` only. Currents above :math:`R_M`, including the continuation
of PynaMIT's own field-aligned currents, belong to MAGE. In two-way
coupling (below) MAGE supplies the response that the stand-ins
approximate. The gap and ionosphere equations do not change.

Conventions
-----------

* :math:`\mathbf n=\hat{\mathbf r}` points out of the gap.
* :math:`\mathbf b` is the perturbation relative to PynaMIT's fixed
  background :math:`\mathbf B_0`.
* :math:`\mathbf g=-\mathbf n\times\mathbf b/\mu_0` is the tangential
  field written as an effective surface current. Positive work
  :math:`\int\mathbf E_t\cdot\mathbf g\,dS` leaves the gap.
* On :math:`R_M` define :math:`c=\hat{\mathbf B}_0\cdot\mathbf n`,
  :math:`C=|c|` and :math:`\mathbf t=\hat{\mathbf B}_0-c\,\mathbf n`, the
  tangential part of the unit background field. The grazing circle is
  :math:`C=0`.
* Tangential fields on the sphere are split into surface-gradient and
  rotational parts:

  .. math::

     \mathbf E_t=-\nabla_S\Phi+\mathbf n\times\nabla_S\Psi,\qquad
     \mathbf b_t=-\nabla_S V+\mathbf n\times\nabla_S T .

Channel 1: potential field (Gauss split)
----------------------------------------

Write the current-free part of the perturbation field near :math:`R_M` as

.. math::

   V=R_M\sum_{\ell m}\Big[e_{\ell m}\Big(\frac{r}{R_M}\Big)^{\ell}
       +i_{\ell m}\Big(\frac{R_M}{r}\Big)^{\ell+1}\Big]Y_{\ell m},
   \qquad \mathbf b=-\nabla V .

* **External coefficients** :math:`e_{\ell m}` belong to sources above
  :math:`R_M`. They are prescribed from MAGE (incoming).
* **Internal coefficients** :math:`i_{\ell m}` belong to PynaMIT's sources:
  the gap currents and the ionospheric currents. They are computed
  (outgoing).
* Above :math:`R_M`, PynaMIT's internal field continues as a potential
  field decaying with radius. There is no surface current at :math:`R_M`
  in this channel.
* The stored energy above :math:`R_M` is

  .. math::

     U_{\rm ext}=\frac{R_M^3}{2\mu_0}\sum_{\ell m}
        \frac{|q_{\ell m}|^2\,\|Y_{\ell m}\|^2}{\ell+1},

  where :math:`q` is the normal field of PynaMIT's internal part on
  :math:`R_M` (exterior_closure.rst). It is part of the magnetic energy
  :math:`H`.

MAGE's coefficients come from the standard Gauss separation of its
perturbation field. Both :math:`b_r` and :math:`\mathbf b_t` are sampled on
the same sphere :math:`R_M`, for :math:`\ell\ge1`; the :math:`\ell=0` part
of MAGE's :math:`b_r` is removed and its size reported:

.. math::

   e_{\ell m}=\frac{(\ell+1)\,p_{\ell m}-b_{r,\ell m}}{2\ell+1},\qquad
   b_{t,\rm pol}=-\sum_{\ell m}p_{\ell m}\nabla_\Omega Y_{\ell m}.

MAGE's internal coefficients are not used. Whatever MAGE implies below its
boundary is replaced by PynaMIT's own sources.

This is the treatment the 2025 paper already uses for potential fields
(its Eqs. 15–20). The poloidal field of field-aligned currents also splits
at :math:`R_M`:

* the paper's Biot–Savart integral (its Eq. 34) from :math:`R_I` to
  :math:`R_M` is PynaMIT's internal part;
* the part from :math:`R_M` to infinity reaches PynaMIT through MAGE's
  :math:`e_{\ell m}`.

Channel 2: field-aligned current (Alfvén conductance)
-----------------------------------------------------

Field-aligned current leaving the gap through :math:`R_M` sees the
magnetosphere as an outgoing shear Alfvén wave.

* For such a wave, :math:`\mathbf b_\perp=\pm\hat{\mathbf B}_0\times\mathbf E_\perp/v_A`
  and :math:`\mathbf E\cdot\mathbf B_0=0`. Together these give, at each point
  of the sphere, :math:`\mathbf g=\Sigma_A\mathbf E_t`, with the tensor
  :math:`\Sigma_A` defined below.
* Since :math:`\nabla_S\cdot\mathbf g=j_r` exactly, the current density
  through the sphere follows. In the slow limit, :math:`\mathbf E_t` is the
  surface gradient :math:`-\nabla_S\Phi`, and :math:`j_r` and the boundary
  potential obey a two-dimensional conductance law,

.. math::

   j_r+\nabla_S\!\cdot\!\big(\Sigma_A\,\nabla_S\Phi_M\big)
   \;=\;I_{\rm in}
   \;\equiv\;j_{r,\rm MAGE}+\nabla_S\!\cdot\!\big(\Sigma_A\,
        \nabla_S\Phi_{\rm MAGE}\big),

with the Alfvén conductance tensor

.. math::

   \Sigma_A=\frac{1}{\mu_0v_A\,C}\big(C^2 I_t+\mathbf t\mathbf t^T\big),
   \qquad
   \nabla_S\Phi\cdot\Sigma_A\nabla_S\Phi
     =\frac{C|\nabla_S\Phi|^2+(\mathbf t\cdot\nabla_S\Phi)^2/C}{\mu_0v_A}.

* :math:`I_{\rm in}` is MAGE's incoming characteristic. An outgoing wave
  has :math:`j_r+\nabla_S\cdot(\Sigma_A\nabla_S\Phi)=0`, so PynaMIT's
  departure from MAGE is purely outgoing.
* Equivalently, :math:`\Phi_M=g_M+R_Aj_r` with the single incoming datum
  :math:`g_M=\Phi_{\rm MAGE}-R_Aj_{r,\rm MAGE}`, where :math:`R_A` is the
  Alfvén resistance defined under "Weak form and state".
* The law is imposed weakly; :math:`I_{\rm in}` is never formed explicitly
  (see the weak form below).
* The tensor does not change sign when the field reverses, so the law is
  the same in both hemispheres.
* Across the field direction the conductance is :math:`C/\mu_0v_A`; along
  it, :math:`1/(\mu_0v_A C)`. For a radial field this reduces to the
  familiar :math:`\Sigma_A=1/\mu_0v_A`.
* At the grazing circle the along-field conductance becomes infinite and
  the transverse conductance vanishes.

  * Finite energy then forces :math:`\mathbf t\cdot\nabla_S\Phi\to0` for
    the departure, so grazing ideality holds automatically.
  * The law joins continuously onto the conjugate-connected lines at the
    separatrix.
  * It does not model finite short exterior loops, which are lossless
    inductive connectors rather than radiators.
  * The separatrix still needs sheet currents. The exact axisymmetric
    switch (:doc:`inductive_gap_model`, "Electric (dual) solve") has a
    sheet in its instantaneous rate whenever the drive is curved at the
    grazing circle, because the upper shells next to the separatrix get a
    finite current rate and the closed shells none.

* Every admissible current pattern carries zero net current through
  :math:`R_M`, since it must close through the ionosphere. The
  :math:`\ell=0` part of :math:`j_{r,\rm MAGE}` is removed and its size
  reported.
* In PynaMIT's magnetic representation, the current leaving through
  :math:`R_M` closes through a curl-free surface current
  :math:`\mathbf K_M=\nabla_S\chi`, with :math:`\nabla_S^2\chi=j_r`. Such a
  sheet adds no poloidal field, and the toroidal field stays inside the
  gap.
* **Load flux is not plasma current crossing the separatrix.** The closure
  sheet and the load's surface current :math:`\Sigma_A\nabla_S\Phi` belong
  to the reduced exterior stand-in. They may carry current across the
  grazing curve, redistributing it between the northern and southern
  branches of :math:`R_M`. Inside the gap the current stays field-aligned,
  :math:`\mathbf j=\alpha\mathbf B_0`, and none crosses the separatrix.
  For :math:`m=0` on a dipole, the load flux across the grazing circle
  equals the upper current through the northern branch, i.e. the
  north–south imbalance of the upper-connected currents.

Only the surface-gradient part of :math:`\mathbf E_t` enters this channel.

Faraday on the sphere
---------------------

The total normal field on :math:`R_M` is the internal part (determined by
PynaMIT's sources) plus the external part (prescribed). Faraday,

.. math::

   \partial_t b_r=-\operatorname{curl}_S\mathbf E_t ,

then determines the rotational part :math:`\Psi` of :math:`\mathbf E_t`.
It is an output, not a boundary datum. There is no independent upper
normal-field coordinate.

Energy
------

For the homogeneous problem (zero MAGE data in both channels and zero
winds), that is, for PynaMIT's departure from MAGE,

.. math::

   \int_{R_M}\mathbf E_t\cdot\mathbf g\,dS
     =\frac{dU_{\rm ext}}{dt}
      +\int_{R_M}\nabla_S\Phi\cdot\Sigma_A\nabla_S\Phi\,dS .

The two channels are orthogonal:

* the rotational electric field does no work on the curl-free closure
  current;
* the gradient electric field does no work on the potential-field trace.

The upper boundary therefore stores or radiates, and never generates
energy. Together with the ionospheric sheet (whose Hall terms cancel) the
departure obeys

.. math::

   \frac{d}{dt}\big(U_{\rm gap+below}+U_{\rm ext}\big)
   =-\int_{R_I}\eta_P|P_\perp\mathbf K|^2dS
    -\int_{R_M}\nabla_S\Phi\cdot\Sigma_A\nabla_S\Phi\,dS\le0 .

Weak form and state
-------------------

Take an admissible test field :math:`\mathbf v`. It is built either from
exactly field-aligned test currents in the gap, which close through the
ionosphere and through a curl-free sheet at :math:`R_M`, or from an
ionospheric equivalent-current field. Then:

.. math::

   (\mathbf v,\dot{\mathbf b})_H
     =-\int_{R_I}\mathbf K_v\cdot\mathbf E_I\,dS
      -\int_{R_M}j_{r,v}\,R_A\,j_r\,dS
      -\int_{R_M}j_{r,v}\,g_M\,dS
      -f^{\rm ext}_v(\dot e),

where :math:`R_A=(-\nabla_S\cdot\Sigma_A\nabla_S)^{-1}` is the Alfvén
resistance on :math:`R_M`, acting on zero-mean currents (:math:`\Phi` is
defined up to a constant), :math:`g_M=\Phi_{\rm MAGE}-R_Aj_{r,\rm MAGE}`,
and :math:`(\cdot,\cdot)_H=\mu_0^{-1}\int\cdot\,dV` over all space.

Each test field is a circuit: a field-aligned current tube closing
through the ionosphere and the upper sheet. The equation is Faraday's law
for that circuit, the rate of change of its flux linkage balanced by its
boundary voltages. The field-aligned legs carry no voltage, so the
electric field never appears in the gap.

The final term is the induction drive of MAGE's external field. It
involves only the test field's normal component on :math:`R_M`:

.. math::

   f^{\rm ext}_v=-\frac{R_M^3}{\mu_0}\sum_{\ell m}
      \frac{2\ell+1}{\ell+1}\,\overline{v}_{r,\ell m}\,\dot e_{\ell m}\,
      \|Y_{\ell m}\|^2 .

It combines the external field's work inside :math:`R_M` with its exchange
with the stored field above. A check: for a perfectly conducting sheet,
it freezes the normal flux at :math:`R_I`. The minimal specification
(``docs/inductive_gap_minimal_specification_2026-12-07.md``) writes the
external field by its radial component on :math:`R_M`, which is
:math:`-\ell e_{\ell m}` here; its weight then reads
:math:`R_M^3(2\ell+1)/(\mu_0\ell(\ell+1))`.

In finite form, :math:`\tfrac{d}{dt}(Hx+Fe)=s-Dx`, where :math:`F\dot e`
is the external drive :math:`f^{\rm ext}`, and:

* **State.** Field-aligned current amplitudes on field-line segments,
  separatrix sheets, and the ionospheric induced field. The independent
  upper potential coordinates of the experiments are removed.
* :math:`H`. All-space magnetic energy of PynaMIT's fields:

  * current fields have no image at :math:`R_M`, and their poloidal parts
    decay freely outward;
  * the radial Green function for the poloidal field uses the decaying
    condition :math:`S'(R_M)=-\ell S(R_M)/R_M` instead of
    :math:`S(R_M)=0`.

* :math:`D`. Ionospheric dissipation plus the Alfvén load
  :math:`L^TR_AL`, where :math:`Lx=j_r(R_M)` and :math:`L^T` carries the
  area weights.

  * :math:`R_A` is well posed: a weighted Poincaré inequality holds, and
    Lax–Milgram applies in the weighted energy space on zero-mean
    currents.
  * **The load has its own basis;** it need not share one with the fields.
    Plain surface spherical harmonics are inadmissible: any function with
    :math:`\mathbf t\cdot\nabla_S\Phi\ne0` on the grazing curve has a
    divergent stiffness entry. On a dipole the :math:`\ell=1`,
    :math:`m=0` entry grows by 21.7 per decade of a grazing cutoff. Do not
    shift or clip :math:`C`.
  * **Footprint pull-back (production).**

    * Extend each potential constantly along its field-line segment
      (extension :math:`P`). Then exactly
      :math:`\nabla_S\Phi\cdot\Sigma_A\nabla_S\Psi=C\,\nabla P_\Phi\cdot\nabla P_\Psi/(\mu_0v_A)`,
      and :math:`C\,dS` is the magnetic flux element divided by
      :math:`|\mathbf B_0|`.
    * The load becomes a regular integral over the upper-connected
      footprint caps, glued at the separatrix footprint.
    * **Coordinate on each cap: the crossing cosine.** Use polynomials in
      :math:`\tau=|\cos\theta_M|`, the cosine of the field line's crossing
      of :math:`R_M` (a function of the footprint), on each branch. Impose
      :math:`\partial_\tau\Phi=0` at the rim for finite load energy.
      Upper currents produced by the switch rate stay finite at grazing
      (:doc:`inductive_gap_model`, "Electric (dual) solve"). For such
      currents, polynomials in the label :math:`t=\tau^2` converge only
      algebraically, while polynomials in :math:`\tau` converge spectrally.
    * The current pairing :math:`\int j_r\psi\,dS` on :math:`R_M` equals
      the integral over the caps of the footprint FAC density times the
      pulled-back potential, because a flux tube carries the same current
      at both ends. It needs no quadrature on :math:`R_M`.
    * Only the existing field-line mapping and its Jacobian at :math:`R_M`
      are needed.
    * On IGRF the formulation carries over, but its conditioning and
      convergence must be re-established. Compared with the dipole, the
      grazing curve is general, azimuthal modes couple, the mapping
      derivatives are numerical, the footprint domains are irregular, and
      the branches are glued along a general curve.

  * **Constrained spherical harmonics (dipole).**

    * Impose :math:`\partial_\theta\Phi=0` on the grazing circle: one
      linear condition per azimuthal order. This is admissible and
      complete.
    * When the load carries flux across the grazing circle (see the
      channel 2 note on load flux), its potential has a kink there,
      proportional to :math:`x|x|` with :math:`x=\cos\theta`, and the
      energy error falls only as :math:`L^{-2}`.
    * One kink function :math:`x|x|(1-x^2)^{m/2}` per order restores fast
      convergence. More kink functions ruin the conditioning.
    * For IGRF this route would need the condition along a grazing curve
      that is not a coordinate line, and kink functions modulated along
      it.

  * **Comparison on a dipole** (``experiments/gap/upper_load_dipole.py``;
    :math:`m=0,1,2`; exact reference for :math:`m=0`). Two classes of
    upper current:

    * currents that vanish at grazing like :math:`C` (amplitudes smooth in
      the label), with and without load flux across the grazing circle;
    * currents that stay finite at grazing, as the switch rate produces.

    .. list-table:: Unknowns per azimuthal order for :math:`10^{-6}` in
       the load energy, and convergence.
       :header-rows: 1
       :widths: 28 36 36

       * - Basis
         - Currents vanishing at grazing
         - Currents finite at grazing
       * - Constrained harmonics
         - 15–16 without load flux; over 128 with it (:math:`L^{-2}`)
         - over 128 (:math:`L^{-2}`)
       * - Constrained harmonics and one kink function
         - 16–33
         - about 64 (:math:`L^{-4}`)
       * - Footprint caps, polynomials in the label :math:`t`
         - 16–17 (spectral)
         - 46–64 (:math:`N^{-3}`)
       * - Footprint caps, polynomials in :math:`\tau`, rim condition
         - 14–30 (spectral)
         - 14–30 (spectral)
       * - Footprint caps, piecewise linear
         - over 1000 (:math:`10^{-4}` at 127–511)
         - not run

    Condition numbers stay below :math:`10^8` at these sizes. For sources
    symmetric about the grazing circle, constrained harmonics of degree
    :math:`2N` and footprint polynomials in :math:`t` of degree :math:`N`
    span the same solution space and agree to :math:`10^{-13}`, which
    cross-checks both assemblies. Recommended: the footprint pull-back with
    polynomials in :math:`\tau` for production, and constrained harmonics
    with one kink function as the independent check on a dipole.

* :math:`s`. The current-channel drive :math:`-\int j_{r,v}g_M\,dS` and the
  wind drive.

The drive never needs a derivative of MAGE's potential, and each entry is
finite for square-integrable data. The response, however, has finite
energy only for **grazing-compatible** data; otherwise its energy grows
like :math:`\log(1/h)` with resolution :math:`h`.

* For the steady state and long-time evolution, :math:`g_M` must satisfy
  :math:`\mathbf t\cdot\nabla_Sg_M=0` on the grazing curve, i.e. lie in
  the energy space of the load. This is the production requirement.
* For the instantaneous rate the rotational trace can cancel the gradient
  trace at grazing; see "Electric (dual) solve" in
  :doc:`inductive_gap_model`. Even then a magnetic discretization
  converges only logarithmically in the separatrix resolution, and its
  energy creeps up much as a divergent one would. Decide finiteness with
  the dual bound.

Limits and what is neglected
----------------------------

* **Radial field.** :math:`\Sigma_A\to I_t/\mu_0v_A`, and the split
  becomes the surface Helmholtz split. Without :math:`e_{\ell m}`, the
  law is PynaMIT's existing radial model (``Simulation(alfven_speed=...)``,
  numerical_model.rst, "Radial FAC induction model") with decaying
  continuation.
* **Uniform inclined field (planar patch), gradient** :math:`\mathbf E_t`.
  The current-channel response equals the slow-limit cold-plasma shear
  response. This is the field-aligned-current projection of the record's
  quasistatic half-space response (br:2136-2205).
* **Neglected (1): the inclined shear wave's poloidal trace.** For inclined
  fields an outgoing shear wave also carries a poloidal and normal
  magnetic field near :math:`R_M`.

  * In a Gauss split this is an external-type field: the field of the
    departure's currents *above* :math:`R_M`, so it is MAGE's
    responsibility.
  * The one-way model omits it. In two-way coupling it returns through
    MAGE's :math:`e_{\ell m}`.
  * Including it locally, as in the record's rank-one law, would model
    exterior currents in PynaMIT and double count them in two-way
    coupling.

* **Neglected (2): current driven by the rotational electric field.** On an
  inclined field, the rotational part of :math:`\mathbf E_t` along
  :math:`\mathbf t` also drives current across :math:`R_M`.

  * This is a slow-limit truncation: the rotational field is of order
    :math:`p/(v_AK)` relative to the gradient field. It grows with
    :math:`\Sigma_H/\Sigma_A` and near grazing.
  * Keeping it in the conductance law would couple the channels and break
    exact passivity.

* **Assumed:**

  * exterior slowness :math:`p/(v_AK)\ll1`;
  * curvature corrections of order :math:`1/(KR_cC)` small;
  * locally uniform :math:`\mathbf B_0` and :math:`v_A` on the horizontal
    scale of the data;
  * no reflection from Alfvén-speed gradients above :math:`R_M`;
  * in one-way coupling, no remote return within the timescales of
    interest.

  These conditions are separate from the inertia-free gap assumption.
  The return-time condition fails near the grazing circle, where exterior
  loops are short.

* **Separatrix layer (limitation).** Because the exterior is frozen while
  the gap responds, ideality at the grazing curve is enforced by the gap
  alone. For :math:`m\ge1` this produces a current layer on the field
  lines next to the separatrix, converging only logarithmically, with a
  decay mode whose damping falls with resolution. It is an artefact of the
  sharp interface: it moves with :math:`R_M` and does not depend on how the
  near-grazing lines are connected. In a complete MHD description the
  plasma on the short exterior loops would share the cancellation; this is
  expected but untested. Away from the separatrix footprint, refining
  changes steady, current-driven and :math:`m=0` responses by a few per
  cent and wind-driven ones by up to 10 %. Inductive responses to
  :math:`m\ge1` external field changes are resolution-sensitive, by up to
  74 % in the ionospheric electric field for isolated external fields.
  These are differences between resolutions, not bounds on the modelling
  error. Against an extended-domain reference with jointly constructed
  exterior data (data rule 5), the coarse levels reproduce the electric
  field after an external jump to within 2 %, while omitting the exterior
  potential impulse costs 20–120 %: for rapid disturbances the exterior
  data matter more than the resolution. Within about 5° of the footprint
  the response is interface-dominated. Production uses one polynomial
  interval per cap; this resolution is part of the approximation and is
  stated with every result (minimal specification, B.10–B.13).

MAGE data rules
---------------

1. **Background and frame.** MAGE's perturbation is MAGE's field minus
   MAGE's own background (its dipole), rotated into PynaMIT's frame at
   each sample time and evaluated on the same sphere :math:`R_M`. Do not
   add the difference between MAGE's dipole and IGRF as a perturbation.
2. **Quantities used.**

   * Channel 1: :math:`b_r` and the poloidal part of :math:`\mathbf b_t`,
     which give :math:`e_{\ell m}`.
   * Channel 2: :math:`j_{r,\rm MAGE}` and :math:`\Phi_{\rm MAGE}`, the
     surface-gradient part of MAGE's :math:`\mathbf E_t`.
   * Load: :math:`v_A=|\mathbf B|/\sqrt{\mu_0\rho+|\mathbf B|^2/c_B^2}`,
     using MAGE's density, field magnitude and Boris speed, so that the
     incoming/outgoing split matches MAGE's own waves. The geometry
     (:math:`\mathbf t`, :math:`C`) is PynaMIT's IGRF.

3. **Resolution.** Band-limit MAGE's data to the spherical-harmonic degree
   resolved by MAGE's inner-boundary grid. Set higher degrees to zero
   rather than inventing them, and report the truncated power.
4. **Grazing compatibility.** MAGE's electric field is ideal with respect
   to MAGE's own field, not IGRF, so :math:`g_M` is generically
   incompatible on the IGRF grazing curve. The geometry there is oblique:
   a potential that varies along the curve is incompatible unless its
   derivative across the curve compensates.

   * Each drive entry stays finite: the weak form weights :math:`g_M` by
     test currents proportional to :math:`C` and needs no derivative of
     it.
   * The response then contains a current concentration at the grazing
     curve whose energy grows like :math:`\log(1/h)`. Convergence studies
     must use compatible data.
   * Compatible data are also far better resolved. On the dipole reference
     (:math:`m=1`), the magnetic energy deficit at the grazing circle is
     about 1000 times smaller for a compatible drive than for an
     incompatible one of the same size.
   * For production, make the **background** part of :math:`g_M` (its
     steady or slowly varying part) compatible only within a fixed band
     around the grazing curve, as wide as MAGE's resolution there (MAGE
     cannot resolve shorter exterior loops). For example, subtract the
     part of :math:`g_M` linear along :math:`\mathbf t`, tapered to zero
     at the band edge. Report the correction. Do not shift or clip
     :math:`C`.
   * Do **not** apply this to the transient part of the data. During
     continuous forcing, ideality constrains the sum of three traces along
     :math:`\mathbf B_0`: the gradient part, the external field's
     rotational part and the rotational field of the currents below
     :math:`R_M`. The boundary imports the first two and computes the third
     itself, so correcting the first to cancel the second presumes that
     the third vanishes. That extension, proposed on 8 December, is
     withdrawn (minimal specification, B.11). On the extended-domain
     reference, removing the grazing slope from jointly constructed
     transient data degrades the response by more than an order of
     magnitude (B.12).

   Report these diagnostics per sample:

   * :math:`\|\mathbf E_{\rm MAGE}\cdot\hat{\mathbf B}_0\|/\|\mathbf E_{\rm MAGE}\|`
     on :math:`R_M` (background mismatch);
   * :math:`\int_{C>C_0}(\mathbf t\cdot\nabla_S\Phi_{\rm MAGE})^2/C\,dS`
     for decreasing :math:`C_0` (grazing incompatibility; growth like
     :math:`\log(1/C_0)` flags it);
   * the Faraday consistency of MAGE's own data,
     :math:`\|\partial_tb_{r,\rm MAGE}+\operatorname{curl}_S\mathbf E_{t,\rm MAGE}\|/\|\partial_tb_{r,\rm MAGE}\|`.

   The lasting fix for background mismatch is a common background field in
   both models.

5. **Joint, time-integrated transient data.** Take :math:`e_{\ell m}` and
   :math:`\Phi_{\rm MAGE}` from the same MAGE state at the same times, and
   pass the transient part of :math:`\Phi_{\rm MAGE}` unchanged. In a rapid
   change the ideal exterior carries a potential impulse
   :math:`\Psi=\int\Phi\,dt=-\int\hat{\mathbf b}\cdot\Delta\mathbf A\,ds`
   along the exterior part of each line, which a reduced model fed only the
   magnetic change misses (20–120 % error in the ionospheric electric field
   after a jump on the dipole reference; minimal specification, B.12).
   Where MAGE's output cadence does not resolve a change, use interval
   averages of :math:`\Phi_{\rm MAGE}` (MAGE's time integral over each
   output interval), held over the interval, instead of interpolated point
   samples, so that a short pulse enters with its full impulse; otherwise
   interpolate as under *Time handling*.

Time handling
-------------

* **Cadence.** PynaMIT reads every MAGE output sample. Integration
  intervals are the sample intervals merged with PynaMIT's other input
  knots. MAGE's output cadence sets the time resolution of the forcing;
  faster variations are not reconstructed.
* **Inputs between samples.** All MAGE boundary data (:math:`e_{\ell m}`,
  :math:`\Phi_{\rm MAGE}`, :math:`j_{r,\rm MAGE}`) are either held at their
  sample values until the next sample, as for PynaMIT's other inputs, or
  interpolated linearly between samples (preferred; see *Accuracy*).
  Neither needs a rate of change from MAGE. With held data every sample is
  a jump, treated as follows.

  * **Channel 2.** A new sample changes only the forcing. The electric
    field and the magnetic rate may jump; the magnetic state stays
    continuous.
  * **Channel 1 (magnetic linkage).** Integrate the linkage
    :math:`p=Hx+Fe` instead of :math:`x`:
    :math:`\dot p=s-Dx` with :math:`x=H^{-1}(p-Fe)`.

    * :math:`p` is continuous at every sample, so a jump in the external
      field gives :math:`H\,\Delta x=-F\,\Delta e`. PynaMIT's currents
      (ionospheric sheet and gap field-aligned currents) answer it
      instantly, exactly as the 2025 paper's shielding current answers a
      step in its imposed field (its Eqs. 31–32).
    * Do not apply a separate shielding jump.
    * The jump is the orthogonal projection of the external increment onto
      PynaMIT's magnetic space, :math:`\Delta\mathbf b=-P_{\mathcal A}\mathbf h`;
      it freezes the normal flux through :math:`R_I`. Both are verified on
      the dipole reference, where a doubled jump violates the primal–dual
      bracket (minimal specification, Appendix B.7).
    * Equivalently, integrate :math:`H\dot x=s-Dx` on each held interval
      with the existing exponential propagator, and add
      :math:`\Delta x=-H^{-1}F\Delta e` at each sample. The states are
      identical.
    * Physically, the shielding currents decay through ionospheric
      dissipation and Alfvén radiation, letting the external field
      penetrate. This is the paper's picture of induction.

  * **Accuracy.** Holding samples is first order in the sample interval.
    Linear interpolation of the samples is second order and uses the same
    data: on the dipole reference 0.5 % against 12 % at 4 s sampling, and
    0.03 % against 2.8 % at 1 s (minimal specification, B.9). Prefer it
    for MAGE data, which sample a continuous process; keep a jump only
    where the data jump.
  * With constant :math:`H` and :math:`D`, each interval can be integrated
    exactly by the exponential propagator, including the linear input
    terms, or by an L-stable implicit method of order at least two.
  * Use linear solves with :math:`H` and :math:`H+h\,a\,D`, never explicit
    inverses. Forming :math:`H^{-1}` explicitly stalls the dipole reference
    at :math:`10^{-3}`; in mass-matrix form the raw coordinates are as
    accurate as energy-orthonormal ones at production resolution, so no
    orthonormalization is needed (minimal specification, B.8–B.9).

* **Other PynaMIT inputs** (conductance, winds) keep the existing
  held-input convention.
* **Load.** :math:`v_A` is fixed for a run, from time-averaged MAGE
  density. It may be updated between run segments; the magnetic state is
  carried across unchanged.
* **Start.** Initialize from PynaMIT's steady state for the first MAGE
  sample. In steady state the shielding has fully decayed, so the
  external field has fully penetrated. The run then does not begin with
  an artificial transient.

Two-way coupling
----------------

* The same two channels form the interface of a standard partitioned
  (characteristic or Robin) scheme.
* At each exchange, at MAGE's ionosphere-coupling interval:

  * MAGE sends its updated :math:`e_{\ell m}`, :math:`\Phi_{\rm MAGE}` and
    :math:`j_{r,\rm MAGE}`;
  * PynaMIT returns :math:`\mathbf E_t` on :math:`R_M`, both gradient and
    rotational parts, as MAGE's inner-boundary condition.

* The outgoing characteristic alone is not enough: it lacks the
  rotational part.
* MAGE's inner boundary must then accept a tangential electric field with
  an inductive (rotational) part.
* The two stand-ins act as the transmission conditions within each
  interval. For energy accounting, the field above :math:`R_M` is MAGE's:
  report PynaMIT's energy below :math:`R_M` only.

Verification required before use
--------------------------------

1. Radial reduction to the existing radial model and its energy identity.
   For the external-field drive, add the frozen-flux check: a perfectly
   conducting sheet keeps its normal flux.
2. Current-channel response for gradient :math:`\mathbf E_t` on a uniform
   inclined patch, against the analytic slow-limit shear response and
   against the field-aligned-current projection of
   ``quasistatic_half_space_response_operators``.
3. The energy identity above, with zero incoming data, for random states
   on a dipole and on IGRF.
4. A round trip of the Gauss separation on synthetic fields with known
   internal and external sources.
5. Grazing behaviour:

   * :math:`R_A` is well posed and convergent under refinement near
     :math:`C=0`;
   * a dipole comparison with the exact short-connector law of
     exterior_closure.rst.

6. Grazing data: drive entries are resolution-independent; the response
   energy converges for compatible :math:`g_M` and grows like
   :math:`\log(1/h)` for incompatible :math:`g_M`. For the instantaneous
   rate, confirm finiteness or divergence with the dual bound: a
   magnetic energy that converges like
   :math:`1/(\log(1/h)+c_0)` looks like log growth at practical
   resolution.
7. Held inputs:

   * the linkage is continuous at samples, and integrating it equals
     applying :math:`\Delta x=-H^{-1}F\Delta e` at each sample;
   * exact interval integration agrees with a fine-step reference;
   * halving the sample interval, or comparing held with linearly
     interpolated inputs, measures the time-discretization error of the
     forcing.

8. The switch test and dual problem (:doc:`inductive_gap_model`) with this
   boundary, starting from the exact axisymmetric references.
9. The grazing observer unit tests and the local grazing controls
   (``experiments/gap/grazing_checks.py``; minimal specification,
   Appendix A). Passed 7 December 2026.
10. The total-trace grazing observer on the actual operators. On the
    dipole grazing circle,
    :math:`\partial_\theta\Phi_M+\partial_\varphi\Psi_M\to0` under
    refinement for :math:`m=1,2` switches and external jumps (the
    integrated impulse at jumps), without being imposed.
