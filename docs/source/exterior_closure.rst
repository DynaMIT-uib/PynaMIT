Deriving a curved exterior boundary
===================================

.. note::

   Archived derivation, kept unchanged below this note. For the current
   upper boundary see :doc:`inductive_gap_numerics` and :doc:`gamera_interface`.

This is a conditional derivation, not a newly selected MAGE boundary.
It establishes how exterior magnetic storage enters the existing state
equations, and gives an exact curved example. It does **not** derive a
unique global exterior from B and density on one sphere. The selected
independently terminated upper boundary and the open validation gates
in :doc:`gap_validation` and :doc:`igrf_validation` are unchanged.
Neither experiment has silently adopted the exterior continuations
derived here; their selected local impedance remains the model to check.

The main distinction is:

* Eliminating a **specified** exterior gives a boundary operator, without
  requiring a second time-evolving volume simulation.
* Specifying that exterior still requires assumptions about its field
  geometry, current continuation and termination.
* A finite inductive continuation can reuse the existing FAC state.
  An exact propagating exterior generally has temporal memory instead.

One-way replay as a coupling interface
-----------------------------------------

Keep the matching sphere fixed. The one-way workflow prescribes incoming
data there and computes the outgoing response without feeding it back into
MAGE. For the existing instantaneous impedance approximation, use

.. math::

   g=-n\times b/\mu_0,\qquad
   d=E_{M,t}-Zg_M,\qquad E_t=Zg+d.

Do not also prescribe the reference normal magnetic field. The evolving
normal trace belongs to the magnetic state and must satisfy surface
Faraday. ``b`` denotes the perturbation relative to the fixed background;
it is not the background-plus-perturbation field. Reference and response
must use the same background, sphere, frame and units.

``impedance_boundary_traces`` exposes the fields, magnetic load, combinations
``E_t-Zg`` and ``E_t+Zg``, and signed work. It does not enforce the boundary
law or reconstruct the ideal normal electric field. For example::

    from pynamit.simulation.electrodynamics.alfven import impedance_boundary_traces

    prescribed = impedance_boundary_traces(E_M, b_M, Z, normal, areas)
    incoming = prescribed["incoming_electric"]
    # E_t and b below are the evolving solution on the same sphere.
    response = impedance_boundary_traces(E_t, b, Z, normal, areas)
    outgoing = response["outgoing_electric"]
    power = response["power"]

These combinations are impedance signals, **not general MHD
characteristics**. Only in the appropriate radial, locally uniform wave
limit are their halves incident/reflected electric amplitudes. This
interface does not establish that the local impedance is an adequate
approximation in general curved geometry.

At synchronization times, update the incoming driving and carry the
magnetic state forward. Do not reset currents, erase magnetic storage,
or deposit an instantaneous energy pulse. Finite input steps may change
E and the magnetic rate, but not the magnetic state. If a reference
coordinate changes discontinuously, rebase the correction by its negative
jump to preserve the physical total.

The signed interval transfer is

.. math::

   W_n=\int_{t_n}^{t_{n+1}}\int_S E_t\cdot g\,dS\,dt.

Positive work leaves the gap. This is the reduced perturbation
magnetic-energy work, not the complete MHD energy flux. If an exterior
continuation stores energy, the transfer includes its energy change as
well as any radiation. The work change relative to a reference retains
the interference terms:

.. math::

   \Delta P=\int_S\left(E_{\rm ref,t}\cdot\delta g
       +\delta E_t\cdot g_{\rm ref}+\delta E_t\cdot\delta g\right)dS.

It is not merely the passive self-power of the correction.

``scripts/tools/check_mage_impedance.py`` now saves reference and response
boundary traces on an explicitly recorded boundary grid, separately from
its comparison grid. Its ``boundary_exchange`` report integrates each
held-input interval with Gaussian quadrature at two orders, controlled by
``--exchange-quadrature-order``. It reports the fine result and signed
fine-minus-coarse change; this is a sensitivity check, not an error bound.
The quadrature does not interpolate across driving jumps or alter input
knots. Saved output-time fields use the right-hand input at interior
knots; the final endpoint uses the final interval's input. Interval
quadrature uses interior points and therefore has no endpoint ambiguity.
Recorded transfer is **not injected into MAGE**. These records are an
experimental interface diagnostic, not a new supported curved workflow.

A later live coupler can use the outgoing response to update MAGE and
obtain subsequent incoming data from that updated solution. It must match
MAGE's characteristic variables, magnetic update and conservative fluxes;
the present Z is not automatically the final coupling law. Any exterior
storage or absorbing load used here as a surrogate must be reconciled
with the live MAGE domain so the same storage or outgoing energy is not
counted twice. No new exterior state, continuation, or coupling framework
is selected by this interface.

Current and potential magnetic fields
--------------------------------------

Let S be the upper sphere, with n pointing from the gap into the exterior.
Use the linearized, fixed, nonzero background B0 and the magnetic
quasistatic approximation (Ampere without displacement current). In an
inertia-free part of the exterior, require

.. math::

   \nabla\cdot b=0,\qquad
   \nabla\times b=\mu_0\alpha B_0,\qquad
   B_0\cdot\nabla\alpha=0,\qquad E\cdot B_0=0.

Because B0 is stationary, the same transport relation holds for
:math:`\dot\alpha`. A current continuation is therefore a geometric
linear map from boundary current coordinates, not another independent
current history. But a line returning to S carries the **same alpha at
both crossings**. Independent northern and southern currents cannot both
be continued along that one line.

Closed current paths that never meet S are not determined by its FAC.
Their amplitudes need their own prescription or history; they cannot be
introduced and then silently inferred from the existing gap state.

For a compatible finite-energy continuation, decompose

.. math::

   b=-\nabla\Psi[q]+\mathcal C\alpha,\qquad q=b\cdot n,

where the first term is harmonic and supplies the prescribed normal
magnetic data, and the second is solenoidal, has the prescribed curl and
has zero normal trace. On a bounded exterior region, specify normal data
on **all** its boundaries; on an unbounded one, specify decay and exclude
nondecaying or infinite-energy fields. Necessary current-balance and
topology constraints must be imposed before constructing these maps.

In a simply connected exterior with those conditions, the zero-normal
curl solution is unique when it exists. It can be built from a particular
current-generated field plus a harmonic correction to its normal trace:
the same mathematical roles as a PFAC field and its boundary images.
This construction includes the **full** current-generated field,
not just its toroidal part.

The trace and storage operators are

.. math::

   g=-\frac{n\times b}{\mu_0}
     =\mathcal G_q q+\mathcal G_\alpha\alpha,\qquad
   U_{\rm ext}=\frac1{2\mu_0}\int_{\Omega_{\rm ext}}|b|^2\,dV.

In particular :math:`\operatorname{div}_S g=\alpha B_0\cdot n`.
A vacuum continuation alone has zero normal current and cannot receive
arbitrary FAC. The missing current term is not a small optional correction.

There is a useful simplification if the current-generated part has exactly
zero normal trace on every boundary:

.. math::

   \int_{\Omega_{\rm ext}}\nabla\Psi\cdot\mathcal C\alpha\,dV
   =\int_{\partial\Omega_{\rm ext}}\Psi\,\mathcal C\alpha\cdot\nu\,dS=0.

Thus the potential and current energies are orthogonal in these
coordinates. They are not generally pointwise orthogonal. Nor does this
remove their coupled boundary traces or the coupling to the gap. A raw
particular Biot--Savart field need not have zero normal trace; its cross
terms cannot simply be dropped.

For the decaying potential part outside a sphere of radius R,

.. math::

   \Psi_{\ell m}(R)=\frac{R}{\ell+1}q_{\ell m},\qquad
   U_p=\frac{R^3}{2\mu_0}
       \sum_{\ell m}\frac{|q_{\ell m}|^2\|Y_{\ell m}\|^2}{\ell+1}.

Physical perturbations have zero net flux; there is no magnetic monopole
coordinate. This potential storage is determined by spherical geometry.
The current-storage operator :math:`\mathcal C^\dagger\mathcal C/\mu_0`
also requires a current continuation.

How storage enters the existing evolution
------------------------------------------

Suppose the chosen finite inductive exterior has been reconstructed as
:math:`b_{\rm ext}=\mathcal F x` using the existing gap coordinates x.
Tangential and normal magnetic traces must match at S, unless a physical
surface current has explicitly been introduced there. This matching may
impose algebraic constraints: it is not permission to attach any
:math:`\mathcal F` to an unchanged magnetic space.

Let :math:`Gx=-n\times\mathcal F x/\mu_0` at S. At an explicitly chosen
outer termination, let Lx be generalized current amplitudes and u their
power-conjugate voltages, with a load :math:`u=ZLx`. Integrate Faraday
against each exterior magnetic basis field. Its volume current does no
work because it is parallel to B0 and E is perpendicular. The result is

.. math::

   G^\dagger E_M=H_{\rm ext}\dot x+L^\dagger ZLx,\qquad
   H_{\rm ext}=\frac1{\mu_0}\mathcal F^\dagger\mathcal F.

The adjoints include the physical area/volume measures and the chosen
port normalization. The sign follows from the inner normal of the
exterior being -n. Equivalently,

.. math::

   \int_S E_M\cdot g\,dS
      =\dot U_{\rm ext}+(Lx)^T Z(Lx).

Adding this equation to the gap work equation cancels the shared boundary
work. For ionospheric sheet-current map K and resistance R_I,

.. math::

   \boxed{(H_{\rm gap}+H_{\rm ext})\dot x
      =-K^\dagger R_I Kx-L^\dagger ZLx+f.}

Here H_gap includes the gap and the field below the ionosphere, not
the exterior region being added. If a model already includes that
continuation's energy, do not add it again: the unshielded radial model
in :ref:`spherical-exterior-storage` is such a case.

All maps can be assembled before integration. There is no additional
exterior state **if its admissible magnetic fields are indeed determined
by x**. No FAC derivative is fitted: the same field map acts on x and
on its derivative. Closed-line constraints and a responding normal trace
must be retained when reducing the coordinates.

This identity is necessary but not by itself a complete reconstruction
theorem. The admissible space must also permit an ideal E satisfying
all components of Faraday and both endpoint laws, including interface
compatibility. A small matrix residual or positive energy does not prove
those properties. Approximate current fields with a nonaligned curl
have additional volume work, as documented in :doc:`boundary_response`.

Do not extend a stationary FAC to infinity and indiscriminately add its
energy. Even the radial field :math:`b_\varphi\propto1/r` has infinite
magnetostatic exterior energy. Its propagating shear response is handled
by radiation, not by adding an infinite inductance. A finite inductive
region and its radiating termination must be distinguished; an exact
eliminated wave exterior may instead require history.

Composition through the existing solver
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The existing ``magnetic_energy_evolution_operators`` already accepts this
composition. No exterior class or additional energy argument is needed:

.. code-block:: python

   A, electric_rate, boundary_rate = magnetic_energy_evolution_operators(
       H_gap + H_ext,
       sheet_current,
       sheet_resistance,
       sheet_area_weights,
       boundary_magnetic_load=G_termination,
       boundary_impedance=Z_termination,
       boundary_area_weights=termination_area_weights,
   )

All magnetic maps in this expression use the same admissible coordinates.
The boundary maps refer to the **actual termination**, not automatically
to the original matching sphere. The example presupposes a derived,
matched continuation; it does not infer one from an energy matrix.

``tests/test_inductive_termination.py`` closes the axisymmetric Hall-free
curved problem below through this production solver. It splits one
specified dipole segment at an intermediate sphere and adds the two
energy operators. The resulting rate and exponential history agree with
the independent unsplit inductance/resistance solution. Northern and
southern branches, both background polarities, nonorthogonal magnetic
coordinates, operator and explicit-matrix inputs, and NumPy/JAX are
exercised. There are six FAC samples and still only six state coordinates.

The same check holds the reference and incoming drive fixed while
changing ionospheric resistance. ``prepare_magnetic_correction`` retains
the reference residual. Magnetic state is continuous at the change,
although its rate and the sheet E change immediately. E reconstructed at
the matching sphere from the gap equals E reconstructed from the exterior;
incoming power there equals exterior energy change plus terminal power.
The terminal drive can supply energy, so total driven boundary power is
not incorrectly required to be nonnegative at every instant.

Removing the exterior energy while keeping the same terminal load fails
the analytic rate comparison. The checked radii are explicit benchmark
inputs, **not MAGE defaults**. This verifies composition for the stated
torsional subspace; it does not implement the general nonaxisymmetric
current/potential continuation or relocate the native MAGE boundary.

An exact curved example: a dipole connector
-------------------------------------------

For a positive dipole moment M use

.. math::

   \psi=\frac{M\sin^2\theta}{r},\qquad
   B_0=\nabla\psi\times\nabla\varphi,\qquad
   b=F(\psi,t)\nabla\varphi,\qquad E=-\Omega(\psi,s,t)\nabla\psi.

Direct differentiation gives

.. math::

   \nabla\cdot b=0,\qquad
   \nabla\times b=F_\psi B_0,\qquad
   \alpha=F_\psi/\mu_0,\qquad E\cdot B_0=0.

Putting :math:`\varpi=r\sin\theta`, the toroidal component of Faraday is

.. math::

   B_0\cdot\nabla\Omega=\frac{\dot F}{\varpi^2},\qquad
   \Omega_2-\Omega_1=\mathcal J_{12}\dot F,\qquad
   \mathcal J_{12}=\int_1^2\frac{ds}{\varpi^2|B_0|}>0,

where s runs in the direction of B0. Along
:math:`r=r_{\rm eq}\sin^2\theta`,

.. math::

   \frac{ds}{\varpi^2|B_0|}
     =\frac{r_{\rm eq}^2}{M}\sin\theta\,d\theta,\qquad
   \mathcal J_{12}
     =\frac{r_{\rm eq}^2}{M}(\cos\theta_1-\cos\theta_2).

The two sphere crossings have
:math:`\sin^2\theta_M=R/r_{\rm eq}`. Retaining their exterior connection
therefore gives the explicit boundary law

.. math::

   \boxed{\Omega_S-\Omega_N
      =\frac{2r_{\rm eq}^2}{M}
         \sqrt{1-R/r_{\rm eq}}\;\dot F.}

The volume measure is :math:`dV=d\psi\,d\varphi\,ds/|B_0|`, so its energy is

.. math::

   U_{\rm ext}=\frac1{2\mu_0}
       \int \mathcal J_{NS} F^2\,d\psi\,d\varphi,\qquad
   P_{\rm in}=\frac1{\mu_0}
       \int F(\Omega_S-\Omega_N)\,d\psi\,d\varphi=\dot U_{\rm ext}.

Crucially :math:`b_r=0` throughout this example: exterior storage is
nonzero even when the normal magnetic perturbation is identically zero.
It uses the existing FAC-associated coordinate F, but it connects the two
crossings. It is therefore **not** the independently absorbed exterior
selected for the MAGE correction.

An explicitly terminated curved segment
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Instead retain only a northern segment from its sphere crossing
:math:`\theta_M` to a chosen absorbing cut :math:`\theta_T`. Impose
the outgoing shear characteristic there:

.. math::

   E_T=-v_{A,T}\widehat B_{0,T}\times b_T,\qquad
   \Omega_T=-\zeta_T F,\qquad
   \zeta_T=\frac{v_{A,T}}{\varpi_T^2|B_{0,T}|}>0.

Eliminating that endpoint gives

.. math::

   \boxed{-\Omega_M=\mathcal J_{MT}\dot F+\zeta_T F},\qquad
   \mathcal J_{MT}=\frac{r_{\rm eq}^2}{M}
                     (\cos\theta_M-\cos\theta_T).

Its entering power per flux measure is

.. math::

   -\Omega_M F/\mu_0
     =\mathcal J_{MT}F\dot F/\mu_0+\zeta_T F^2/\mu_0.

This is magnetic storage plus a positive outgoing load, with the same F
on both sides. It needs neither a density profile in the inductive
segment nor another dynamic coordinate. But the cut and its load are
physical approximations that must be specified. Choosing the cut at S
sets its added inductance to zero; choosing a farther cut adds storage.
Boundary B and density at S alone do not select one of these choices.
The characteristic at the cut is a declared termination, not a proof of
transparency for arbitrary curved exterior modes.

``test_exterior_storage.py`` independently differentiates a nonconstant
F(psi) field to verify force-free current, ideality and volume Faraday,
integrates the geometric inductance along the dipole, and checks the
signed Poynting flux at both sphere crossings and at absorbing cuts.
It also tests the potential/current energy orthogonality by volume
quadrature. These are analytic CPU oracles, not a dipole MHD solver or
a validation of arbitrary nonaxisymmetric MAGE fields.

The exact wave boundary, when an exterior is specified
------------------------------------------------------

For comparison, retain exterior inertia and assume stationary, cold ideal
plasma about a **current-free** background B0, with positive mass density.
The no-flow, zero-initial-perturbation Laplace equations are

.. math::

   \rho p v=\frac{(\nabla\times b)\times B_0}{\mu_0},\qquad
   E=-v\times B_0,\qquad pb=-\nabla\times E.

Parallel motion is unforced and omitted. Define
:math:`P_\perp=I-\widehat B_0\widehat B_0^T`. Eliminating v and b gives

.. math::

   \boxed{P_\perp\nabla\times\nabla\times E
             +\frac{p^2}{v_A^2}E=0,\qquad E\cdot B_0=0.}

Curvature is contained in the spatially varying constraint and the curl,
not a substitution of a local parallel wavenumber. If the background
has current, the linearized force also includes j0 cross b; the displayed
operator is then insufficient. This qualification matters if actual MAGE
fields, rather than the fixed geomagnetic background, define the exterior.

For prescribed admissible e=E_t at S and decaying/outgoing behavior at the
other boundaries, the boundary map is

.. math::

   \mathcal Y_{\rm ext}(p)e
      =\left.\frac{n\times\nabla\times E}{\mu_0p}\right|_S.

This is a Dirichlet-to-Neumann map: boundary E determines the conjugate
magnetic trace. Eliminating interior coordinates is possible at setup or
in frequency space; it does not imply a memoryless time-domain map.
No external fluid variables need appear in the ionospheric API.

For a decaying solution, integration by parts gives

.. math::

   \langle e,\mathcal Y_{\rm ext}(p)e\rangle_S
       =\frac1{\mu_0p}\int|\nabla\times E|^2dV
        +\frac p{\mu_0}\int\frac{|E|^2}{v_A^2}dV.

Consequently for :math:`\operatorname{Re}p>0`,

.. math::

   \operatorname{Re}\langle e,\mathcal Y_{\rm ext}(p)e\rangle_S
       =\operatorname{Re}p
          \int\left(\frac{|b|^2}{\mu_0}+\rho|v|^2\right)dV\geq0.

The same signs reproduce the uniform and radial spherical benchmarks.
This is a passivity identity for an existing admissible solution, not
a blanket existence theorem at singular or grazing traces. At
:math:`c=\widehat B_0\cdot n=0`, ideality requires
:math:`\widehat B_{0,t}\cdot e=0`; arbitrary tangential data cannot be
extended by dividing by c. The global trace domain must be resolved.

For any consistent finite discretization, let K and M be the curl and
inertial Gram matrices in an ideal-electric basis. Split boundary and
interior coordinates. With A(p)=K+p²M and no other boundary term,

.. math::

   Y_{\rm weak}(p)=\frac1{\mu_0p}
     \left[A_{bb}-A_{bi}A_{ii}^{-1}A_{ib}\right].

This states exactly what gets eliminated. Its coefficients depend on the
chosen exterior geometry and plasma profile; its frequency dependence
usually becomes temporal history. Gauge removal and actual trace spaces
must be handled before this solve, not hidden by a pseudoinverse.

The cold shear/fast equations and ideality are consistent with
`Fitzpatrick's cold-plasma derivation
<https://farside.ph.utexas.edu/teaching/plasma/lectures/node73.html>`_.
`Lysak (2004)
<https://doi.org/10.1029/2004JA010454>`_ explicitly treats dipole geometry,
inclined ionospheric boundaries and propagation modified by Alfvén-speed
gradients. Neither source supplies the particular reduced MAGE boundary
derived or chosen here; the reductions and checks above are stated
separately.

What this means for the one-way MAGE correction
-----------------------------------------------

For a specified linear exterior, the affine boundary relation is

.. math::

   g=\mathcal Y_{\rm ext}*E_t
       +\left(g_M-\mathcal Y_{\rm ext}*E_{M,t}\right),
   \qquad \delta g=\mathcal Y_{\rm ext}*\delta E_t.

Initial exterior perturbations need their corresponding source/history.
Surface Faraday still gives
:math:`\partial_t\delta b_n=-\operatorname{curl}_S\delta E_t`; prescribed
reference data must satisfy the same compatibility. An exterior operator
does not remove the reference residual from the gap evolution.

There is a concrete simple architecture: match the magnetic fields,
assemble a finite inductive H_ext in the same state coordinates, and
apply an explicit radiating load at the chosen termination. The missing
choice is not a new programming abstraction. It is **which exterior
continuation and termination that matrix represents**.

For the current independently terminated correction, the connected
dipole operator above must not be inserted silently. Nor does adding
only the vacuum potential energy settle the oblique current contribution.
A precomputed curved operator is feasible under stated continuation
assumptions; a unique, fully validated, boundary-data-only replacement
for the current MAGE law has not been established by this derivation.
