.. _inductive-gap-numerics:

Computing induction and ionospheric heating
===========================================

Start with a wind or an upper boundary history. Construct a
``Simulation``, call ``evolve_inductive_gap`` and inspect
``joule_power``, ``closed_joule_power`` and ``alfven_power`` in W.
The first two measure the whole sheet and a subset of that sheet.
Only the third represents energy leaving through the upper load.
See `Running a small linkage experiment`_ for a complete example.

The gap model uses the same upper current
for the Alfvén load and the magnetic return, as in the wind
experiment. It accepts generator voltage and incident radial field.
It requires no field-line connection beyond the upper sphere.

Check ``fields.upper_closure`` before comparing saved results.
Older studies used :doc:`upper_boundary`. The published
electric-field mapping workflow remains available.

The magnetic flux through a loop joining two conjugate arcs can
change even when the field-aligned voltage is zero. To retain
that contribution the solver evolves the magnetic flux linkage
of independent current circuits. The sequence is

#. Close the field-aligned currents on the ionospheric and upper
   spheres and include divergence-free ionospheric currents.
#. Assemble magnetic work, sheet resistance and the upper load
   once at fixed geometry and conductance.
#. Evolve the currents, then recover electric fields in the sheet
   and integrate the dissipation in the neutral frame.

The field-line probes used to verify Faraday's law are separate
from these steps. See :doc:`inductive_gap_model` for assumptions,
:doc:`gamera_interface` for the incident field convention and
:doc:`inductive_gap_status` for numerical evidence.

Currents and orientation
------------------------

We work in the model frame with radius, southward colatitude and
eastward longitude, in that order. The outward unit normal is
:math:`\hat{\mathbf r}` at both radii. Surface gradients include
the inverse radius. The angular gradient on the unit sphere is
:math:`\nabla_\Omega`. The ionosphere at :math:`R_I` is a thin
conducting sheet. In the gap up to the coupling sphere :math:`R_M`
we use a fixed potential background field, negligible inertia and
ideal magnetoquasistatics.

.. math::

   \nabla\times\mathbf b=\mu_0\alpha\mathbf B_0,\qquad
   \mathbf B_0\cdot\nabla\alpha=0,\qquad
   \mathbf E\cdot\mathbf B_0=0.

One field-aligned current amplitude therefore applies along each
connected segment. A flux tube carries the signed measure
:math:`j_r\,dS=\alpha B_{0r}\,dS`. A closed line has one
amplitude shared by its footprints. A line crossing the upper sphere
has a separate amplitude on each connected leg. A current confined
to the separatrix is integrated as amperes per radian of label
longitude. Current density on the ordinary area cannot represent
this measure.

A line amplitude :math:`\Lambda` gives a tangential magnetic
jump of magnitude :math:`\mu_0|\Lambda|/h_\perp` inside the
gap. Here :math:`h_\perp` is the length per radian projected
perpendicular to the field line on the separatrix. The two
sides can evolve continuously in time while differing in
space.

Let :math:`L` be the apex radius. By default on the closed band we expand
:math:`\alpha` in Legendre polynomials of
:math:`2(L-R_I)/(R_M-R_I)-1`. On each cap we expand the
current per crossing coordinate :math:`\tau`, zero at grazing.
For longitude order :math:`m` the corresponding density has a
factor :math:`(1-\tau^2)^{m/2}/\tau` multiplying a polynomial
on one interval. Every nonzero order has a sine and cosine.
Where the background lacks axial symmetry the orders couple.

At the lower and upper boundaries the curl-free parts of the
horizontal currents obey

.. math::

   \nabla_S\cdot\mathbf K_I=-j_{r,I}, \qquad
   \nabla_S\cdot\mathbf K_M=+j_{r,M}.

We impose one zero net current condition, including the two line
measures. Each closed tube already contributes zero because
the current enters and leaves at conjugate footprints. Apply
the constraint only to cap and rim currents. Mixing a closed
tube into this constraint can obscure its small magnetic energy
in a thin gap. Closure sheets belong to the corresponding circuits.
Independent divergence-free ionospheric currents
:math:`-\hat{\mathbf r}\times\nabla_\Omega Y_k` complete
the current space. We write the independent amplitudes as
:math:`y=(u,v)`, with field-aligned and equivalent currents
respectively.

Resolving the footprint
-----------------------

In the common-current model a line current can change the normal
sheet current across its footprint. Hall coupling can then require a
change of tangential current to keep the tangential electric field
continuous. A smooth Fourier or harmonic stream forces the same
slope on both sides at every finite truncation.

For integrated wind studies start with the default polynomial
profiles. Check the resolution of the observable of interest.
The energy and heating can stabilize even as a narrowing volume
current and a sheet exchange current. Use one-sided values and
check total current over a fixed physical width.

For an independent footprint check one can use
``current_basis="local", stream_degree=12``. Refine the surrounding
sheets and magnetic representation as well as the current basis.
The local option replaces the polynomials by clamped cubic splines
in the normalized apex height on the belt and :math:`\tau` on each
cap. The knots cluster toward both endpoints. The pole and grazing
factors and both independent line currents are unchanged.
The number of profiles is ``closed_count`` on the belt and
``cap_degree + 1`` per cap. Up to four profiles span the corresponding
polynomial space. The radial integration splits at each closed
apex knot, since a shell intersects only those tubes with apex
above it. Resolve the upper voltage tests independently.

The closed current can vary rapidly between two sampled lines.
For each magnetic shell, set :math:`e=\sin\lambda_*` at the
separatrix footprint and let :math:`w` be the crossing cosine of
that line on the shell. Use :math:`t` for the local crossing
cosine divided by :math:`w`. Then the normalized apex height is

.. math::

   u(t)=1-\frac{w^2}{e^2}\frac{1-t^2}{1-w^2t^2}.

If :math:`\ell_i` is the cardinal polynomial for Gauss row
:math:`i` with weight :math:`a_i`, integrate each profile
:math:`p` on its knot intervals and use

.. math::

   p_i^* = \frac{1}{a_i}\int_0^1 \ell_i(t)\,p(u(t))\,dt .

This integrates the product of the profile and the interpolant
of the remaining factor. The two conjugate crossings use the
same moments in both the magnetic work and the lower current
closure. Only the one-dimensional polynomial calculation needs
additional nodes. The physical current density at an observation
point still uses :math:`p(u)`. The cap and the line sources keep
their separate rules.

The regional lower sheet is the sum of a particular closure current and
:math:`-\hat{\mathbf r}\times\nabla_\Omega f`. Integrating independent
slopes in the three regions gives a continuous :math:`f`.
The stream therefore adds no line source. In traced coordinates
the surface Jacobian divided by its determinant transports the
current while preserving the flux across each curve.

Compute the particular closure by integrating charge conservation
in label latitude from the south pole. For :math:`x=\sin\lambda`,
:math:`s=\sqrt{1-x^2}` and longitude :math:`\phi`,

.. math::

   \partial_x(s K_\theta) = R_I j_r + \partial_\phi(K_\phi/s).

Here the current and source are in label coordinates, with the
physical radial flux preserved. At each footprint add
:math:`\Lambda/R_I` to :math:`s K_\theta`. Balance the integral
along each meridian by a smooth return across the belt. The zero
net radial current makes a periodic longitude primitive possible.
The free stream can change that return. Both parts contribute to
the magnetic moments.

Let :math:`P_c,P` project the closure and free currents onto the
retained rotational harmonics. At fixed :math:`v=P_c u+P a`,
solve the remaining sheet equations against every variation
:math:`\delta a` for which :math:`P\delta a=0`. These variations
have zero linkage at the chosen magnetic resolution. This gives
:math:`(u,a)=T y+c(t)`. The reduced lower work and forcing are
:math:`T^\mathsf{T}D_I T` and
:math:`T^\mathsf{T}(s_I-D_I c)`, including both Hall blocks.
The magnetic state has its original dimension. The output stores
the reconstructed stream coefficients in ``stream_amplitude``.
The stream longitude order defaults to the highest retained
magnetic order. Raise ``stream_order`` at fixed magnetic resolution
to test changes along the IGRF footprint. Refine the stream,
field-aligned current and magnetic resolutions independently
when interpreting one-sided values.

Flux, voltage and energy
------------------------

The magnetic field :math:`\mathbf b_i` per unit circuit includes
the interior potential field and the decaying continuation above
the coupling surface. Define :math:`\mathbf h_k` by an incident
radial harmonic of unit coefficient at :math:`R_M`. Its amplitude
:math:`e_k` is in tesla. In a common real basis define

.. math::

   (b,c)_H &= \mu_0^{-1}\int_{\mathbb R^3}\mathbf b\cdot\mathbf c\,dV,\\
   H_{ij} &= (b_i,b_j)_H,\quad F_{ik}=(b_i,h_k)_H,\\
   D_{ij} &= \int_I \mathbf K_i\cdot R_{\rm ion}\mathbf K_j\,dS
             + (J^\mathsf{T} K_A^{-1} J)_{ij},\\
   s_i &= -\int_I\mathbf K_i\cdot\mathbf E_{\rm wind}\,dS
           -\langle j_{i,M},g_M\rangle_M .

Here :math:`\mathbf E_{\rm wind}=-(\mathbf U\times\mathbf B_0)_h`
and :math:`\mathbf E_I=(R_{\rm ion}\mathbf K)_h+\mathbf E_{\rm wind}`.
The Pedersen term dissipates energy. The Hall term changes the
solution and does no net work. Both off-diagonal blocks of the
resistive work must be assembled.

The upper load tests current moments :math:`J_{ki}=\langle
g_k,j_{i,M}\rangle_M` against continuous potential functions
shared at the rim. Writing :math:`c=\hat{\mathbf B}_0\cdot
\hat{\mathbf r}`, :math:`\mathbf a=\hat{\mathbf B}_0-c\hat{\mathbf r}`
and :math:`\Sigma_A=1/(\mu_0 v_A)`, their stiffness is

.. math::

   K_A(\phi,\psi)=\int_M\Sigma_A\left[
    |c|\,\nabla_S\phi\cdot\nabla_S\psi+
    \frac{(\mathbf a\cdot\nabla_S\phi)(\mathbf a\cdot\nabla_S\psi)}
         {|c|}\right]dS.

At each Fourier order :math:`m`, the two branches have a common
potential and zero crossing-coordinate slope at the rim. The
dipole and Legendre current calculations use

.. math::

   g_\pm=(1-\tau^2)^{m/2}\big[a+\tau^2 p_\pm(\tau)\big]T_m(\phi),

where :math:`T_m` is a sine or cosine. This spans the entire admissible
polynomial space of degree :math:`N` with independent polynomials
of degree :math:`N-2`. Omit the constant for order zero and subtract
one area mean per function, including its value on the rim.

In the meridional gradient energy the squared polar factor supplies
a power of :math:`1-\tau` and the inverse inclination grows as
:math:`1/\tau` near grazing. The choice

.. math::

   \frac{d}{d\tau}\left[\tau^2 P_k^{(2,m)}(1-2\tau)\right]
     =(k+2)\tau P_k^{(1,m+1)}(1-2\tau)

makes the derivative polynomials orthogonal for the leading weight
:math:`\tau(1-\tau)^{m+1}`. This is a change of basis only.

For the common IGRF sheet with ``current_basis="local"``,
replace the bracket by a clamped
B-spline expansion in :math:`\tau`, keeping the same polar and
longitude factors. There are :math:`N+1` coefficients per leg
before constraints, with :math:`N` given by ``load_degree``.
Use degree :math:`\min(12,N)` on uniform intervals. Equate the first
two coefficients on both legs to one shared value. This enforces
both slopes while leaving the one-sided curvatures independent.
For order zero fix this value to zero before removing the area
mean. A single interval recovers the polynomial space.

The reason for local support is the sensitivity of ordinary
current at grazing to the third voltage derivative. A prescribed
line with zero adjacent current tests this derivative separately
from the coupled solution.
At modest resolution a local voltage can miss high Legendre
current modes. The simulation keeps polynomial voltages with
those currents.
The result records ``load_basis`` as ``jacobi`` or ``spline``.

Both choices integrate the physical metric and field.
Factor the resulting positive stiffness by Cholesky.
For a gradient reference field the generator voltage is
:math:`g_M=\Phi_{\rm ref}-R_A j_{\rm ref}`. Use the reference
moments directly in :math:`J^\mathsf{T}K_A^{-1}J_{\rm ref}`.
The incoming potential and the incident field are independent
input channels. The potential constraint on steady data does
not replace the voltage associated with a transient.

For the independent circuits, Faraday's law gives

.. math::

   p=Hy+Fe,\qquad \dot p=s-Dy,\qquad U_B=\tfrac12 y^\mathsf{T}Hy.

A magnetic jump with bounded voltage preserves linkage.
An imposed voltage impulse increments linkage by its time
integral. For smooth data,

.. math::

   \dot U_B=y^\mathsf{T}s-y^\mathsf{T}D_{\rm sym}y
             -y^\mathsf{T}F\dot e,\qquad
   D_{\rm sym}=(D+D^\mathsf{T})/2 .

This identity checks the signs, Hall work and upper passivity.
For constant load one can propagate linearly interpolated inputs
in Cholesky coordinates of H. The degree-80 experiments also
use an L-stable implicit second-order method with one factored
stage matrix. No explicit inverse of H is needed.

One upper current for magnetic and electrical work
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use the same tensor as in the load stiffness, with
:math:`G=-\nabla_M` and the adjoint taken with physical area,

.. math::

   S &= \Sigma_A(|c| I+\mathbf a\mathbf a^\mathsf T/|c|),\qquad
   G^* S (\mathbf E_M-Gg_M)=j_M,\\
   \phi &=(G^*S G)^{-1}j_M,\qquad \mathbf K_M=S G\phi.

Here :math:`g_M` is the generator voltage at zero load current.
The total tangential field contains the gradient of this voltage,
the gradient contribution from :math:`\phi` and a circulation
fixed by surface Faraday induction. Only the first two do work
against the sheet. The source term is :math:`-\int_M j_M g_M\,dS`.
At fixed divergence the sheet minimizes resistive work. A
divergence-free current would be orthogonal to it in the
resistance metric. Thus the electrical work of the sheet is
already included in the load. What changes is its magnetic field.

``gap_alfven_load`` solves for the voltage coefficients and, with
``sheet_basis``, integrates the resulting current against each
rotated harmonic. In Schmidt normalization these give

.. math::

   M_{ih}&=\int\mathbf K_{M,i}\cdot
        (-\hat{\mathbf r}\times\nabla_\Omega Y_h)\,d\Omega,\\
   \Delta P_{ih}&=\frac{\mu_0 R_M M_{ih}}{4\pi n(n+1)},\qquad
   \Delta H=R_M^2(P M^\mathsf T+M P^\mathsf T+\Delta P M^\mathsf T).

Here :math:`P` is the poloidal scalar on the upper sphere before
adding the rotational sheet. ``gap_upper_sheet_work`` accounts for
general harmonic norms. ``gap_inductance`` carries the field
inward with :math:`(R_I/R_M)^n` and updates the magnetic work
before the circuit constraints. The toroidal part already carries
the prescribed divergence, including the two rim currents.

At a simple fold the two sides of the upper boundary share a
voltage. Its transverse derivatives can have different one-sided
limits. Check the radial electric field on each side separately.

The lower footprint of the tangent field line poses a different
problem. Current conservation fixes a jump in the normal sheet
current. With Hall coupling, continuity of the tangential electric
field can then require a jump in tangential current. A finite
sum of smooth rotational harmonics cannot supply that jump.
Converged regional powers alone give no bound on the local
error in a loop voltage near this footprint.

For the common sheet in IGRF the traced positions on both
branches are differentiated together near the upper tangency.
A signed crossing coordinate makes the position regular there.
The gradient transformation uses the common tangent without
averaging the two electric fields. With ``stream_degree`` the
lower sheet can also carry a tangential current jump.

Which integrations enter the solution?
--------------------------------------

The magnetic work splits into orthogonal toroidal and poloidal
parts. The first is the contribution of radial current at each
radius. With the inverse angular Laplacian acting on mean-free
sources its contribution to H is

.. math::

   \mu_0\int_{R_I}^{R_M}r^4
      \int j_{r,i}(-\Delta_\Omega)^{-1}j_{r,j}\,d\Omega\,dr.

On a product sphere, Fourier transformation in longitude reduces
the inverse to a cumulative integral for the zero mode and to
:math:`e^{-m|s-s'|}/(2m)` otherwise, where
:math:`s=\operatorname{artanh}(\sin\lambda)`. The sweeps include
the jumps at both rims. Many source functions share latitude
rows, so the same operator may act first on unit rows and then
on their linear combinations.

On a traced sphere we pair the same signed current measures on
a centered dipole at identical labels. For traced unit positions
:math:`x` and reference positions :math:`w` the remaining kernel is

.. math::

   -\frac{1}{2\pi}\log\frac{|x-x'|}{|w-w'|}.

The logarithmic singularities cancel. The ratio still depends
on direction near coincidence. We integrate the nearest rows
in longitude and use point values on distant rows. The same
scalar inverse gives the divergent current. Only the regular
correction needs numerical differentiation within each part.
Averaging across a rim would smear its current jump.

Choose the radial quadrature independently of the integration
along a field line. On the piece next to :math:`R_M` the change
of variable gives :math:`R_M-r \propto z^4`. Even the product
of two polynomials of degree :math:`p` in normalized shell height,
including :math:`dr`, can have degree :math:`8p+3` in :math:`z`.
The default uses :math:`\max(16,4(p+1))` Gauss nodes per piece,
where :math:`p` is ``closed_count - 1`` for global polynomials
and at most three for local splines. This resolves that polynomial
example. The actual apex coordinate and the magnetic kernels
also contain nonpolynomial factors. Check convergence by increasing
``radial_nodes_per_piece`` at fixed magnetic and current resolution.
A positive magnetic energy matrix by itself does not establish
accuracy. The outermost node approaches the upper surface as the
inverse eighth power of the node count. If a node rounds onto a
boundary, the calculation stops. Use fewer nodes per piece in
that case and check the sensitivity to the radial rule.

Files from before this option used eight nodes per piece.
Reconstruction keeps their original rule. To change the energy
integral, rerun the evolution.

For the poloidal part the transverse volume current is projected
onto spherical harmonics. In the dipole, pair conjugate cap
rows. An odd function of the signed latitude coordinate in
the test can contain the reciprocal of the radial main
field. The even part is regular. Use the singular integration
weights only for the odd part. Each degree n uses the radial Green
factor :math:`r_<^n/r_>^{n+1}`. The surface current of the
same harmonic has inner poloidal scalar
:math:`a_n=\mu_0 R_I/(2n+1)` per amplitude. Write
:math:`w_k=R_I^2 n(n+1)\int Y_k^2\,d\Omega`. The mutual block
is :math:`w_k P_{i,k}(R_I)` and sheet self-inductance is
diagonal with entries :math:`w_k a_n`. The external linkage is

.. math::

   F_{ik}=\frac{R_M^2(2n+1)}{\mu_0}
                   P_{i,k}(R_M)\int Y_k^2\,d\Omega .

Here :math:`b_{r,k}=n(n+1)P_k/r`. Keeping the harmonic norms
explicit avoids assuming unit-normalized PynaMIT coefficients.

These volume, sheet and load integrals define the discrete
operators and are reused for every time step at fixed geometry
and conductances. Field-line integration of the vector potential
is a separate verification. For an ideal line from a to b in the
Mie gauge it checks

.. math::

   \Phi_b-\Phi_a=-\int_a^b\partial_t\mathbf A\cdot d\mathbf l.

The line probes, independent volume-energy reconstruction,
off-grid checks and narrow-strip diagnostics add no parameters to
the evolution. For code see ``gap_inductance``, ``gap_ionosphere``,
``gap_alfven`` and ``gap_evolution``. Individual ideal-line
probes live in ``gap_voltage``.

Comparing steady and time-dependent forcing
-------------------------------------------

For the wind experiment, hold each spatial phase fixed, solve
the steady equations and average the powers. Reversing the order
of the same phases gives the same steady average. In the periodic
solution the magnetic flux changes between phases. Compare the two
regional powers before interpreting a change in their sum.

A useful independent check follows from the frequency-domain
equations with the same forcing phasor and opposite signs of
the temporal frequency,

.. math::

   (D\pm i\omega H)y_\pm=f,\qquad
   W_+-W_-=-\Re\left[y_-^*\frac{D-D^\mathsf{T}}2 y_+\right].

Here :math:`H` is the inductance after any dipole reduction,
and :math:`W_\pm=\Re(f^*y_\pm)/2` includes sheet and load work.
Subtract the contraction of the positive-frequency equation
with :math:`y_-^*` from the adjoint of the negative-frequency
equation acting on :math:`y_+`. The symmetric magnetic work
cancels. Evaluate the remaining Hall term independently by
integrating the two current fields on the sheet. It is a cross
term between experiments, with no contribution to the heat in
either experiment.

The published formulation uses different upper current conditions.
To isolate gap induction, keep the upper load and forcing fixed
and retain ionospheric induction in the control calculation.

Distinguish the lower dip equator from the field lines that just
touch the upper sphere. The geometry check looks for a regular
radial maximum on the traced rim. It cannot establish global
topology. In particular, verify convergence of local fields
separately from integrated current, magnetic energy and heating.
A narrow band of current can approximate a sheet at finite
resolution. The voltage, the line current alone and its field
can have different errors.

Running a small linkage experiment
----------------------------------

The opt-in method ``Simulation.evolve_inductive_gap``
uses the prepared magnetic basis and physical radii. The conductance
is fixed. The wind and the two upper inputs vary linearly between
their own sample times and hold their last values thereafter. Include
initial zeros explicitly. The initial circuit amplitudes are zero.
An incident field already present at zero seconds contributes its
initial linkage. The public workflow takes continuous samples.
The lower-level ``gap_linkage_evolution`` accepts repeated
knots for field jumps, initial amplitudes and voltage impulses.

Here a wind grows from rest and reverses. We use the common upper
current, local field-aligned currents and a continuous stream with
independent slopes across the footprints. The small dipole example
illustrates the workflow. Refine the spatial resolution before
interpreting local currents. Coordinates are in the background
field's model frame. Use m/s, m, S and seconds since ``t0``.

.. code-block:: python

   import numpy as np
   from pynamit import InputPreparation, Simulation, SimulationResults

   inputs = InputPreparation(
       Nmax=6, Mmax=1, Ncs=6, RI=6500e3, RM=9567.15e3, main_field_B0=30e-6
   )
   grid = inputs.model_grid
   one = np.ones(grid.size)
   inputs.set_conductance(pedersen=5 * one, hall=8 * one, grid=grid)
   x = np.cos(np.deg2rad(grid.theta))
   phi = np.deg2rad(grid.phi)
   speed = np.array([0, 80, -80])[:, None]
   south = speed * (2 * x**2 - 1) * np.cos(phi)
   east = -speed * x * np.sin(phi)
   inputs.set_neutral_wind(south, east, grid=grid, time=[0, 60, 120])

   simulation = Simulation.from_inputs(inputs)
   fields = simulation.evolve_inductive_gap(
       np.arange(0, 121, 5), alfven_speed=1e6,
       current_basis="local", cap_degree=5, closed_count=5,
       stream_degree=8, load_degree=12,
   )
   cap_power = fields.joule_power - fields.closed_joule_power
   print(cap_power, fields.closed_joule_power, fields.alfven_power)
   simulation.save("wind-run", artifact_storage="netcdf")
   saved = SimulationResults.from_directory("wind-run")
   print(saved.inductive_gap.upper_Br)
   assert simulation.outputs["inductive_gap"] is fields
   assert saved.outputs["inductive_gap"] is saved.inductive_gap

A quantity for comparison with plasma drift measurements is the
outward component of :math:`\mathbf E\times\mathbf B_0/|\mathbf B_0|^2`.
Use the electric field in the Earth frame. The radial component of
the drift only needs the two horizontal electric components. It
remains defined where the radial magnetic field vanishes.

.. code-block:: python

   from kompe import SphericalGrid

   sheet = saved.inductive_gap
   nodes = SphericalGrid(theta=sheet.theta.values, phi=sheet.phi.values)
   Br, Bt, Bp = saved.geometry.main_field.evaluate(nodes, saved.geometry.RI)
   drift = (sheet.E_theta * Bp - sheet.E_phi * Bt) / (Br**2 + Bt**2 + Bp**2)
   print(drift.sel(time=60))  # m/s, positive upward

This drift applies just above the sheet. For an instrument at a
different altitude, first calculate the electric field there,
including the changing magnetic flux between the two levels. Then
apply the instrument's viewing geometry and sampling. Directly
mapping the total electric field would remove part of the effect
we want to measure.

Add upper data before creating the simulation.
The incident radial perturbation in T and incoming potential in V
share timestamps and the mean-free ``inputs.geometry.poloidal_basis``.
Each array has shape (time, harmonic). A missing upper stream means both
are zero. For a magnetic sensitivity test pass a zero potential explicitly.

.. code-block:: python

   inputs.set_coefficients(
       "gap_boundary",
       {"external_Br": incident, "incoming_potential": potential},
       time=sample_seconds,
   )

For common current, ``incoming_potential`` is the generator voltage
at zero crossing current. ``external_Br`` is the regular incident
perturbation, excluding the magnetic field of the return sheet.
The solver determines the crossing current and the total ``upper_Br``.
An archived current and voltage together calibrate the generator.
An archived total radial field alone cannot specify the incident
field. See :doc:`gamera_interface` for the separation, signs and
units. A smooth generator voltage can differ from the scalar
potential of the total field in the Mie gauge. Its slope
along the background field must vanish at upper grazing for finite
work. The sampled check uses a tolerance of 1e-8 times the rms
angular gradient at each input knot. This is a necessary check on
IGRF.

Use a fresh simulation for each history. The ordinary ``boundary_Br``,
prescribed current, radial Alfvén option and equivalent wind forcings
belong to different models. The gap always couples closed lines, includes
both rims, uses an open magnetic exterior and takes its Alfvén speed in
m/s at evolution. Ordinary time integrator and coupling controls have
no role in these equations. The saved ``inductive_gap`` dataset owns the
actual resolution, speed, quadrature, energy and field history.

* ``E_theta``, ``E_phi`` are southward and eastward in V/m. Use ``area``
  in square metres with ``joule_heating`` to recover ``joule_power`` in W.
  Both solvers evaluate the Pedersen work from the sheet current and
  the local magnetic inclination. The Hall term enters the electric
  field and affects how the currents flow. Its direct work vanishes.
  ``closed_line`` marks the two closed footprints. Their integral
  is ``closed_joule_power``. Subtract it from the total for cap power.
  ``jr`` gives the radial volume current just above the ionosphere.
  It excludes the line measures on the rims.
* ``Br`` and ``ground_Br`` are total perturbation coefficients in T at
  the ionosphere and ground. Apply the stored geometry's poloidal basis
  in its own harmonic order. The space below the ionosphere is insulating.
* ``amplitude`` and ``linkage`` are conjugate coordinates in the
  zero-net-current basis. With ``circuit_basis="closed_first"``
  the order is closed tubes, independent cap and rim combinations,
  then equivalent currents. Earlier files without this attribute
  used a null space over all field-aligned currents. Compare
  physical fields and energies across the two bases. The raw
  coordinates are basis dependent. ``alfven_power`` is the passive
  loss in W.
* ``upper_Br`` gives the total radial perturbation at the top (T),
  in the same harmonics as ``Br``.
  The upper electric field follows from a second surface solve
  for the circulation. Use ``reconstruct_gap`` to recover it.
* For IGRF inspect the signed ``grazing_obliquity`` in degrees
  from the crossing normal towards the curve tangent.
  ``grazing_theta`` and ``grazing_phi`` locate the samples.

Recovering the fields and checking the laws
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Rebuild the spatial operators once per live or reopened result.
The example uses model seconds, geocentric radii in metres and
model-frame colatitude and longitude in degrees. Choose a point
strictly between the two shells, away from the separatrix.

.. code-block:: python

   from kompe import SphericalGrid

   gap = saved.reconstruct_gap()
   fields = gap.at(60.0)
   print(fields.ionosphere, fields.upper, fields.power)
   site = SphericalGrid(theta=[30.0], phi=[35.0])
   r = (gap.RI + gap.RM) / 2
   print(fields.volume(r, site)[["B", "dB_dt", "E", "j", "drift"]])
   print(fields.separatrix(gap.RI))
   print(fields.line_balance([20, 55, -55], [0, 35, 35]))

Each point has three orthonormal components in the order radial
outward, south, east. ``K`` on a spherical shell uses south and
east in A/m. ``B0`` is the fixed field and ``B`` includes the
incident and induced perturbations. On each shell ``B`` means the
gap-side trace and ``B_other`` the opposite trace. Their tangential
jump follows from the surface current. ``j`` in A/m² excludes the
two line measures. ``drift`` is :math:`\mathbf E\times\mathbf B_0/B_0^2`.
Magnetic energy density and Poynting flux use the perturbation.
The neutral-frame ``joule_heating`` and passive ``load_loss``
differ from the signed electrical work of the two sheets.

The independent unknowns are the currents :math:`y`. At a requested
time, advance from the previous saved state using the same exponential
evolution, with every intervening input knot. Recover the rate from

.. math::

   H\dot y = s - D y - F\dot e .

Here :math:`e` denotes the incident magnetic coefficients. This
is Faraday's law tested around the independent current paths.
The solver checks that :math:`H` is positive definite on that
space. One state and one driver history then give one rate.
They determine both radial magnetic traces. Prescribing the total
upper field or the delivered current again would constrain a
response already determined by the solve. In particular, the
two ends of a closed line need not have equal electric fields.
The voltage integral accounts for the changing flux between them.

At a knot
use ``side="left"`` or ``side="right"`` (default). The run endpoints
use the available side. A change in the driver slope can change
the electric field while the magnetic field remains continuous.
At saved times the code checks linkage, energy, fields and losses
against the recorded values.

Inside the gap use one vector potential in the Mie gauge,

.. math::

   A_r = \mu_0 r^2\chi,\qquad
   \mathbf A_t=-\hat{\mathbf r}\times\nabla_\Omega P,\qquad
   \mathbf B=\nabla\times\mathbf A,\qquad
   \mathbf E=-\partial_t\mathbf A-\nabla\Phi .

Here :math:`-\Delta_\Omega\chi=j_r` includes the line currents.
Use the same Green functions as in the magnetic energy. Project
the gradient part of the lower electric field to obtain a
mean-free :math:`\Phi_I`. Continue the potential by integrating
:math:`-\partial_t\mathbf A` along the field. Start each closed
line at its southern footprint, including for points on its northern
leg. Start each cap line at its own footprint. The resulting
volume electric field has no separate mapping prescription.
Each shell reports ``Phi`` relative to its own mean. The volume
shares the lower reference. Compare voltages along pairs of
upper-reaching lines to eliminate the upper reference.
For a transverse crossing the two sheet positions approach as
:math:`\sqrt{R_M-r}`. A quadratic change of variable resolves
that endpoint in the full line integral.
``volume(..., electric=False)`` skips the expensive line integrals.

The default reconstruction uses a continuous voltage with separate
slopes on either side of the last closed line. Check the potential
degree independently of the magnetic truncation, for example

.. code-block:: python

   print(gap.potential_degree)
   finer = saved.reconstruct_gap(potential_degree=32)
   compare = finer.at(60.0)
   print(compare.ionosphere.potential_residual)

The reconstruction projects
:math:`-R(\mathbf E_t+\partial_t\mathbf A_t)` onto gradients of
continuous functions of the field-line labels. The lower belt
and caps use the same profiles as the current stream. The two
upper legs use separate polynomial slopes with one shared
value. The scalar is in the Mie gauge, distinct from the
potential of the upper resistive load. Its slope at grazing
can include the induction term. The fit uses the reference
sphere measure in label coordinates. Residuals use physical
south and east components in V/m.

With ``potential_degree="auto"`` the degree is half the smallest
latitude row count on any part, rounded down. This gives at least
two quadrature rows per degree. It is a starting resolution.
An explicit positive degree must be below that row count.
Each sphere uses longitude orders through the smaller of this
degree and the highest order with both phases resolved. To
reproduce earlier harmonic reconstructions use
``saved.reconstruct_gap(potential_degree=None)``. The choice
changes the reconstructed potential, line voltages and volume
electric field. It leaves the sheet laws and trajectory unchanged.

Check ``potential_residual`` on each sphere and ``loop_residual``
on independent lines. A good fit to both surfaces can still
leave a voltage difference between them. The evolution tests
Faraday's law against the represented current patterns. A
single field line can sample finer structure. Refine the
longitude order of the field-aligned currents (``max_order``)
as well as the cap and closed profiles. Increasing the magnetic
degree alone at fixed current order misses this test.

The two sheet laws give independent tests of this construction.
At finite resolution these comparisons have measurable residuals.

* ``faraday_residual`` on a shell tests radial Faraday induction
  in the retained harmonics. ``current_residual`` tests charge
  conservation in amperes, including the rim currents.
  ``potential_residual`` is the tangential field left after
  representing the gradient and induction in the magnetic basis.
  The upper load voltage and generator voltage are distinct from
  the projected scalar potential of the total field.
* ``line_balance`` uses magnetic footprint latitude and longitude
  in degrees. A closed line runs south to north. Both cap branches
  share one upper potential reference. Subtracting the first cap
  result removes that arbitrary constant, so only the other cap
  lines supply independent tests. ``loop_residual`` is in volts.
* ``check_volume(r, site)`` compares curls and divergences using
  a wider stencil than the one used for local derivatives. Vary
  ``step_m``, ``spacing_m`` and the line quadrature ``node_count``
  separately. Each check costs seven probes. The current estimate
  is :math:`\alpha\mathbf B_0`. Differentiating a truncated magnetic
  field can give a large local error in that current near a sheet.
  ``ampere_residual`` measures this discrepancy in A/m². Use
  ``electric=False`` to check the magnetic field alone. For IGRF, tracing
  the shells can take minutes even for one electric field value.
* ``power.residual`` sums the rate of self magnetic energy,
  :math:`y^\mathsf T F\dot e` and both integrals of
  :math:`\mathbf K\cdot\mathbf E` in watts. This global comparison
  cannot establish local agreement.
* ``separatrix(r)`` returns both legs, signed outward current in
  A per radian of label longitude, physical sheet current and
  the required cap-minus-belt magnetic jump. The normal points
  into the cap. At the lower boundary the two fits use separate
  cap and belt samples. At the upper boundary the entries are
  the southern and northern limits. Vary ``width`` and resolution
  before interpreting extrapolations. Never infer a point current
  density by dividing a line measure by an arbitrary width.

For separate interior values, select a crossing by its point index
in ``fields.separatrix(r)``. The two probes below lie 100 m to
either side along a great circle normal to the crossing curve.
The components at each probe use its local spherical frame.

.. code-block:: python

   pair = fields.across_separatrix(
       r, [0], distance_m=100, step_m=10, electric=False
   )
   print(pair.B.sel(side="cap"), pair.B.sel(side="belt"))

Decrease both distances to approach a trace and check the result
against ``B_jump``. A point value on the current sheet would need
a model of its internal structure.

Check the fitted conductance and wind on the integration points
when refining the magnetic basis. A sparse input grid can fit its
own samples accurately while introducing large variations between
them. For example, repeat the wind calculation with twice the
number of input cells per edge and compare the two regional powers.
Use the projected wind in independent checks of Ohm's law.

Vary ``load_degree`` and
``load_order`` separately from the current profiles. In a dipole
the degree must exceed ``cap_degree`` by at least two, and a
larger margin can be important. Load order defaults to
``max_order`` with two additional orders for the common sheet
on IGRF. The solver checks the number of tests available.
That count alone cannot establish adequate resolution. The IGRF
implementation weights the line density by apex flux, recorded
as ``rim_basis="apex_flux"`` in the result.

For currents near upper grazing, first vary ``load_order`` at fixed
current and magnetic resolution. Compare the radial current on
each leg and the sum of sheet and volume current in a fixed band.
The latter can stay nearly constant while the current at the
boundary changes. Then refine ``load_degree`` and the cap profiles
independently.

This dense CPU path is for interactive experiments and supports
dipole and traced IGRF fields. For IGRF include every magnetic order
and specify ``max_order`` for the currents. Tracing can dominate the
cost. Before constructing shells the solver checks its estimated
dense workspace against 768 MiB by default. The environment variable
``PYNAMIT_GAP_RSS_LIMIT`` sets the budget in bytes. This estimate
cannot bound resident memory, especially during field tracing.
Start small and monitor memory while refining the solution.

Checking lower-boundary sampling
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A wind can have finer latitude structure than the magnetic basis.
Sampling it at the magnetic resolution can drive spurious currents.
For spherical harmonics let :math:`N,M` be the sheet degree and order,
:math:`N_u` the wind degree, and :math:`N_g,M_g` the highest degree
and order present in either log conductance field. The lower rule
allows for both the wind work and the resistance work.

.. math::

   L = \\max(N + N_u,\\ 2N + 10N_g), \\qquad
   d = \\max(0, \\lceil L/2 \\rceil - 80).

Use :math:`64+d` cap rows and :math:`48+d` closed rows per hemisphere.
Use at least :math:`2M+10M_g+2` longitudes, the shell longitude count
and twice one plus the largest order of either supplied input basis.
For a cubed sphere use at least the cells per edge in each latitude
interval and four times that number around a ring.

The factor ten allows for higher harmonics generated when converting
log magnitude and log Hall/Pedersen ratio to physical resistance.
It is a tested starting point. There is no finite harmonic cutoff
for that conversion in general. For sizing this allowance only,
ignore Schmidt coefficients of magnitude at most :math:`10^{-12}`
to avoid counting projection roundoff. The solver evaluates every
input coefficient. The magnetic and upper rules stay unchanged.

For a convergence check use fresh simulations with the same inputs
and current space. Double the latitude and longitude counts together.

.. code-block:: python

   for factor in (1, 2):
       fields = Simulation.from_inputs(inputs).evolve_inductive_gap(
           [0, 1, 30], alfven_speed=1e6, ionosphere_refinement=factor
       )
       print(fields.cap_rows, fields.closed_rows, fields.longitudes)
       print(fields.joule_power.values, fields.ground_Br.values[-1])

Compare integrated work and magnetic coefficients at common times.
Compare electric fields after projection onto a common grid or basis,
since their sample points change. Increase sampling again when the
changes matter for the application. Check sharp conductance structure,
cubed-sphere interpolation and traced footprints especially carefully.
Doubling both axes quadruples the number of lower points. The dense
workspace check uses the refined counts.
