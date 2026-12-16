.. _inductive-gap-model:

Inductive gap model
===================

The ionosphere is a conducting sheet. Field-aligned currents connect
its two hemispheres and couple it to a prescribed magnetospheric
boundary. The *gap* is the region between those spheres.

For a loop made of two fixed field lines and the arcs between their
footprints, Faraday's law equates the difference of electric line
integrals on the two arcs to the negative rate of change of the
enclosed magnetic flux. In a steady state the two arcs have equal
potential differences. During a transient the current system has
magnetic energy and its initial flux linkage matters.

`Laundal et al. (2025) <https://angeo.copernicus.org/articles/43/803/2025/>`_
retain induction in the ionosphere. In their connected solution
they neglect the flux correction in deriving Eq. (29) from Eq. (27).
Here the sheet law is unchanged. We keep the flux term and replace
prescribed polar currents by a passive Alfvén load. No exterior
plasma is evolved.

How the model works
-------------------

Winds push conducting gas across the main magnetic field. A
voltage supplied from above also drives current. Some current
flows sideways in the ionosphere. Some follows the magnetic
field to another footprint or crosses the upper sphere. We
close the latter current on that sphere, using the same current
to compute both the voltage drop and the magnetic field. Its
conductance describes the assumed response of the exterior.
No response depends on how a field line connects outside the sphere.

The incident magnetic field is a separate input. The field made
by the changing currents adds to it, including at the top. Flux
through each circuit resists rapid changes in current. This lets
the two ends of a field line respond differently during a
transient even with perfect conduction along the line. With fixed
forcing and a settled field, the inductive voltage vanishes.
Electrical resistance still determines the current and heating.

See :doc:`inductive_gap_numerics` for the current equations and
:doc:`gamera_interface` for the two upper inputs.

What is prescribed and what is solved
--------------------------------------

The public gap calculation is an experimental, linear, one-way
model. Specify a fixed dipole or IGRF background, two radii, the
height-integrated Pedersen and Hall conductances, and the driving
histories. The conductances and load are fixed during a run.
A wind alone is sufficient for the travelling-pattern experiment.
With magnetic or electrical driving from above, specify the incident
radial perturbation :math:`e` in tesla and the generator potential :math:`g`
in volts. State the initialization used for each comparison.
The public trajectory starts from rest. A periodic solution selects
the repeated response after transients decay.

#. **Follow the current.** Take outward radial current as positive
   on both spheres. Between them the perturbation current is parallel
   to the fixed main field. One amplitude describes a connected tube.
   A closed tube links its two lower footprints. Each leg that reaches
   the upper boundary is independent of any continuation beyond it.
   Include currents confined to the separating surface in charge
   balance. The surface divergences are :math:`-j_{r,I}` below
   and :math:`+j_{r,M}` above.
#. **Close each circuit.** The thin ionospheric sheet obeys Ohm's
   law in the neutral frame. Its divergence-free current is part
   of the solution. At the top, the inclined-field Alfvén conductance
   sets the load. At a given crossing current, choose the return
   sheet of least resistive loss. Use that same sheet in the magnetic
   field calculation. This is the common-current assumption.
   It permits transverse electric circulation from induction.
   The passive load approximates a plasma response. No exterior
   wave propagation or time delay is calculated.
#. **Evolve the flux.** For independent circuit amplitudes :math:`y`
   and fixed geometry, the linkage :math:`p` and its rate obey

   .. math::

      p = H y + F e, \qquad \dot p = s - D y .

   :math:`H` pairs the magnetic fields of complete circuits and
   :math:`F` couples them to the incident field. :math:`s` contains
   wind and generator work per unit current. :math:`D` includes
   the ionospheric resistance and upper load. Its symmetric part
   gives dissipation. Hall currents change phases without adding
   dissipation. The decaying field used in the magnetic energy
   integral is the field of these currents. It specifies no exterior
   plasma or field-line connection.
#. **Check the response.** The delivered current and total upper
   radial magnetic field are outputs. A reference voltage and
   current can calibrate the generator for an assumed load.
   Imposing both as further conditions on the evolving response
   would remove degrees of freedom. With bounded voltage a wind
   step preserves linkage. A jump in the incident field can change
   the currents immediately to preserve the same linkage.

The public gap solver assumes an insulating Earth. It does not
advance the magnetosphere.

What the comparison means
--------------------------

PynaMIT is the software used for both calculations. The
`published formulation <https://angeo.copernicus.org/articles/43/803/2025/>`_
maps the total tangential electric field between connected
footprints and prescribes polar currents. It already includes
ionospheric induction and the poloidal magnetic field of
field-aligned currents. The common-current model retains the
changing flux through loops that follow field lines. It also allows
the upper current to respond. A direct comparison changes both
the induction assumption and the polar boundary.

In equilibrium the electric field is a potential gradient with
a minus sign. Ideality makes the potential constant along each
connected field line. The two formulations then agree on the
closed-line condition, subject to the usual regularity and gauge
conditions. Their polar data can still give different solutions.
A comparison of travelling winds with their stationary phases
under the same load measures the effect of induction in the
coupled system. Isolating the extra contribution from the gap
requires a control that keeps induction through the ionosphere
and changes only the additional linkage.

For the field-line flux argument see
`Laundal et al. (2025), Sect. 3.2.1, Eqs. (27)–(29) <https://doi.org/10.5194/angeo-43-803-2025>`_.
The archived `PynaMIT v1.0.0 <https://doi.org/10.5281/zenodo.17421994>`_
is the reference software for the published method. It predates
the common-current implementation.

Interpreting local fields
-------------------------

For an ideal field line the electric field along the line vanishes.
An electric voltage difference between the two arcs of a loop
can still be physical. Compare that difference with the negative
flux rate before interpreting any discrepancy as a numerical error.
See :doc:`inductive_gap_status` for checks and limitations.

The surface separating closed tubes and upper-reaching legs can
carry a current sheet and a finite tangential magnetic jump. Nearby
volume current can concentrate integrably. These effects can persist
in steady state. An electric potential can have a continuous trace
and different transverse slopes. Use one-sided fields and integrals
over specified bands. Finite magnetic energy and stable heating do
not establish a peak current or convergence at the exact tangency.

For the boundary conditions used in earlier validation studies
see :doc:`upper_boundary`.
