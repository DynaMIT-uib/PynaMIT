Preparing the magnetospheric inputs
===================================

The gap solver accepts two independent time series. The generator
voltage drives current through the assumed upper load. The incident
radial magnetic perturbation contributes to the flux through each
circuit. Here we derive both from a reference solution at the
coupling sphere. The calculation is one way. There is no connection
of field lines outside the sphere and no update of GAMERA.

What crosses the interface
--------------------------

Use the outward normal :math:`\mathbf n` from the gap toward
GAMERA at radius :math:`R=R_M`. Use SI units. Subtract the
same stationary, curl-free main field from both magnetic fields
before analysing the perturbation. Define

.. math::

   b=\mathbf n\cdot\delta\mathbf B,\qquad
   J\mathbf v=\mathbf n\times\mathbf v,\qquad
   q=-J\delta\mathbf B_t/\mu_0,\qquad j=\nabla_M\cdot q .

Here :math:`b` is the **total radial perturbation** in T.
Ampère's law gives the current density :math:`j` in A/m²,
positive into GAMERA. The magnetic trace :math:`q` has units A/m.
The physical matching conditions for a stationary interface
without a physical surface current are continuity of :math:`b`,
:math:`\delta\mathbf B_t` and :math:`E_t`. A physical current
sheet would require its own magnetic jump law.

Preparing the gap inputs
------------------------

Write :math:`G=-\nabla_M`, :math:`G^*=\nabla_M\cdot` and
:math:`A=G^*SG` for the upper conductance operator. With
:math:`c=\hat{\mathbf B}_0\cdot\mathbf n` and
:math:`t=\hat{\mathbf B}_0-c\mathbf n` its tensor on the tangent
plane is

.. math::

   S=\frac{|c|I+tt^{\mathsf T}/|c|}{\mu_0 v_A} .

Use the finite-work weak form at tangency, with a common voltage
on the two sides, one constant gauge and zero net current.
Include any line current in the weak divergence. The expression
above is never evaluated by division at :math:`c=0`.

The common current :math:`K(j)=SGA^{-1}j` closes the magnetic
calculation. The voltage conjugate to current is
:math:`w(E)=A^{-1}G^*SE`. Thus for every test current :math:`a`,

.. math::

   \int_M K(a)\cdot E\,dS=\langle a,w(E)\rangle_M,\qquad
   g=w(E_{\rm ref})-A^{-1}j_{\rm ref} .

The generator voltage :math:`g` and the incident radial field
:math:`e` are the two gap inputs. During a one-way replay they
are functions of time supplied independently of the evolving gap.
The delivered current obeys :math:`w(E)=g+A^{-1}j`. A gradient
reference gives :math:`w(G\Phi_{\rm ref})=\Phi_{\rm ref}` up to
a constant. A future coupled calculation would require the full electric field.

To find :math:`e` from a shared magnetic trace, remove the
auxiliary return from :math:`q`. Its remainder has zero
divergence on the sphere. With :math:`\nabla_\Omega=R\nabla_M`,

.. math::

   q=K(j)+J\nabla_\Omega p_*/\mu_0,\qquad
   b=e+i,\qquad p_*=-e/n+i/(n+1).

The last two equations apply to each harmonic of degree
:math:`n\geq1`. The decaying radial field :math:`i` includes
the gap and the common return. The gap solver assumes an insulating Earth. Solving gives

.. math::

   e=\frac{n}{2n+1}\,[b-(n+1)p_*].

A conventional Gauss fit to the physical field gives
:math:`p_{\rm raw}` from the gradient part of
:math:`\delta\mathbf B_t`. That fit also sees the gradient field
:math:`\mu_0 J K` contributes on the inner side of the auxiliary
return. For real Schmidt harmonics with squared norm
:math:`4\pi/(2n+1)`, the required subtraction is

.. math::

   e=e_{\rm raw}-D j,\qquad
   (Dj)_{nm}=\frac{\mu_0}{4\pi}
      \int K(j)\cdot(-J\nabla_\Omega Y_{nm})\,d\Omega .

Indeed :math:`p_*-p_{\rm raw}=(2n+1)(Dj)_{nm}/[n(n+1)]` by
projection of the tangential jump. The correction vanishes for
a curl-free return. Apply it once to a sheet-free plasma trace.
A provider of an already separated :math:`e` can supply that
field directly. Inferring a generator from an archived state
remains a modelling choice.

How to read a one-way archive
-----------------------------

There are **two independent inputs** to the gap even when an
archive contains a current, a voltage and a magnetic field.

* **Electrical drive.** A reference current and a reference
  electric field specify one operating point of the assumed load.
  The slope of the response comes from :math:`S`. Subtract the
  voltage drop required by the reference current to get :math:`g`.
  The new solution satisfies

  .. math::

     j-j_{\rm ref}=A\,[w(E)-w(E_{\rm ref})].

  It reproduces the reference current at the reference voltage.
  With only a convection potential available, use its gradient
  as the reference electric field and state this approximation.
  An imposed current history in addition to :math:`g` would
  prevent that current from responding to the ionosphere.

* **Magnetic drive.** Apply the separated :math:`e` in T. The
  current used to remove the auxiliary return from an archive
  is :math:`j_{\rm ref}`, held fixed in this preprocessing.
  A provider of total :math:`b` alone leaves its split unknown.
  Requiring that total throughout the replay defines another
  boundary condition. The changing incident flux enters the
  linkage equation once. A constant incident perturbation still
  contributes to the measured field.

For ``Simulation.evolve_inductive_gap`` put :math:`g` in
``gap_boundary.incoming_potential`` (V) and :math:`e` in
``gap_boundary.external_Br`` (T). Use one frame, clock and
reference radius for both. The upper potential must pass the
finite-work check in :doc:`inductive_gap_numerics`. Avoid adding
the ordinary prescribed ``boundary_jr``. The output ``jr`` is at
the ionosphere, while ``upper_Br`` is the total radial perturbation
at the coupling sphere.
