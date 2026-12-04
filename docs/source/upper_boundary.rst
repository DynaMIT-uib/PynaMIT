.. _upper-boundary:

Upper boundary and coupling to MAGE
===================================

**Status:** specification adopted 4 December 2026 for the inductive-gap
model. It replaces the full tangential impedance used in the validation
experiments (:doc:`boundary_response`). Implementation and verification
are pending; the required checks are listed at the end of this page.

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
  * Open question, to test first: does the separatrix still need explicit
    sheet currents under this law? The resistance between the two
    crossings of a near-separatrix field line vanishes as the loop shrinks,
    and current cannot spread along the grazing circle. Field-aligned
    current may therefore be continuous across the separatrix. If so, the
    following can be removed: the separatrix sheets, the logarithmic and
    grazing-trace current families, and the footprint compatibility
    problem under conductance changes.

* Every admissible current pattern carries zero net current through
  :math:`R_M`, since it must close through the ionosphere. The
  :math:`\ell=0` part of :math:`j_{r,\rm MAGE}` is removed and its size
  reported.
* In PynaMIT's magnetic representation, the current leaving through
  :math:`R_M` closes through a curl-free surface current
  :math:`\mathbf K_M=\nabla_S\chi`, with :math:`\nabla_S^2\chi=j_r`. Such a
  sheet adds no poloidal field, and the toroidal field stays inside the
  gap.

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
      -\int_{R_M}j_{r,v}\big(\Phi_{\rm MAGE}-R_A\,j_{r,\rm MAGE}\big)dS
      -f^{\rm ext}_v(\dot e),

where :math:`R_A=(-\nabla_S\cdot\Sigma_A\nabla_S)^{-1}` is the Alfvén
resistance on :math:`R_M`, acting on zero-mean currents (:math:`\Phi` is
defined up to a constant), and :math:`(\cdot,\cdot)_H` integrates over
all space. The final term is the induction drive of MAGE's external field.
It involves only the test field's normal component on :math:`R_M`:

.. math::

   f^{\rm ext}_v=-\frac{R_M^3}{\mu_0}\sum_{\ell m}
      \frac{2\ell+1}{\ell+1}\,\overline{v}_{r,\ell m}\,\dot e_{\ell m}\,
      \|Y_{\ell m}\|^2 .

It combines the external field's work inside :math:`R_M` with its exchange
with the stored field above. A check: for a perfectly conducting sheet,
it freezes the normal flux at :math:`R_I`.

In finite form, :math:`H\dot x=-Dx-f(t)`, with:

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
  * Numerically, any basis function with
    :math:`\mathbf t\cdot\nabla_S\Phi\ne0` on the grazing curve gives
    logarithmically divergent stiffness entries. Assemble :math:`R_A` in a
    basis adapted to that curve, or in a mixed form; do not shift or clip
    :math:`C`.

* :math:`f`. The current-channel drive (from :math:`\Phi_{\rm MAGE}` and
  :math:`j_{r,\rm MAGE}`), the external-field drive (from
  :math:`\dot e`), and winds.

The drive never needs a derivative of MAGE's potential. It is bounded
whenever :math:`\Phi_{\rm MAGE}` is square-integrable and
:math:`j_{r,\rm MAGE}` has zero mean.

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
4. **No explicit modification at grazing.** MAGE's electric field is ideal
   with respect to MAGE's own field, not IGRF.

   * The weak form weights :math:`\Phi_{\rm MAGE}` by test currents
     proportional to :math:`C` and needs no derivative of it, so no
     projection, taper or clipping is applied.
   * The mismatch is not removed: the reconstructed total electric field
     still violates :math:`\mathbf t\cdot\mathbf E_t=0` at :math:`C=0`.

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

Time handling
-------------

* **Cadence.** PynaMIT reads every MAGE output sample. Integration
  intervals are the sample intervals merged with PynaMIT's other input
  knots. MAGE's output cadence sets the time resolution of the forcing;
  faster variations are not reconstructed.
* **Held inputs.** All MAGE boundary data (:math:`e_{\ell m}`,
  :math:`\Phi_{\rm MAGE}`, :math:`j_{r,\rm MAGE}`) are held at their sample
  values until the next sample, as for PynaMIT's other inputs. No rate of
  change is needed.

  * **Channel 2.** A new sample changes only the forcing. The electric
    field and the magnetic rate may jump; the magnetic state stays
    continuous.
  * **Channel 1 (pre-shielded external field).** A jump in the external
    field is answered instantly by PynaMIT's currents (ionospheric sheet
    and gap field-aligned currents), exactly as the 2025 paper's shielding
    current answers a step in its imposed field (its Eqs. 31–32).

    * Define this instantaneous response algebraically:
      :math:`s(e)=-H^{-1}F\,e`, where :math:`F\dot e` is the external drive
      :math:`f^{\rm ext}`. It is computed once.
    * Treat MAGE's field together with :math:`s(e)` as the imposed
      external field.
    * The dynamic state :math:`y=x-s(e)` is then continuous at every
      sample. It obeys :math:`H\dot y=-Dy-D\,s(e)-f_{\rm other}`, whose
      forcing is held constant between samples.
    * Physically, the shielding currents decay through ionospheric
      dissipation and Alfvén radiation, letting the external field
      penetrate. This is the paper's picture of induction.
    * The formulation is equivalent to adding the jump :math:`s(\Delta e)`
      to the state at each sample.

  * **Accuracy.** Holding samples is first order in the sample interval;
    shorten the interval to refine. Holding the rate instead (linear
    interpolation of :math:`e`) would be second order and uses the same
    data.
  * With constant :math:`H`, :math:`D` and held forcing, each interval is
    integrated exactly by the existing exponential propagator.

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

6. Bounded, resolution-independent drives for grazing-incompatible
   :math:`\Phi_{\rm MAGE}`.
7. Held inputs:

   * the pre-shielded state is continuous at samples, and is equivalent
     to applying the jump :math:`s(\Delta e)`;
   * exact interval integration agrees with a fine-step reference;
   * halving the sample interval, or comparing with linear interpolation
     of :math:`e`, measures the time-discretization error of the forcing.

8. The re-derived switch test and dual problem (plan, Phase 1) with this
   boundary.
