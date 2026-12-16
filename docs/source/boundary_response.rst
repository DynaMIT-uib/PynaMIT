Boundary response and comparison models
=======================================

For the common-current formulation on a dipole or IGRF field, start
with :doc:`inductive_gap_model`. This page describes the radial
benchmark and the earlier boundary calculations used for comparison.
The `full derivations and numerical history
<https://github.com/DynaMIT-uib/PynaMIT/blob/3ea5b86c84db0150c4c7098d9116600ec7757d09/docs/source/boundary_response.rst>`_ remain available at their original
revision.

Radial Alfvén response
-----------------------

With a radial main field and a finite upper radius, the optional
Alfvén load evolves a toroidal magnetic potential together with the
induced radial field. In this example the wind vanishes and a
voltage starts the current. The initial condition sets both
perturbations to zero. A restart must retain both magnetic states.

.. code-block:: python

   import numpy as np
   from pynamit import Simulation

   simulation = Simulation(
       Nmax=4, Mmax=4, Ncs=8,
       RI=6.5e6, RM=1.0e7,
       main_field_kind="radial",
       alfven_speed=8e5,            # fixed boundary speed, m/s
       magnetic_boundary_shielding=True,
       integrator="exponential",
       save_equilibria=False,
   )
   grid = simulation.model_grid
   simulation.inputs.set_conductance(
       pedersen=np.full(grid.size, 5.0),
       hall=np.full(grid.size, 3.0), grid=grid,
   )
   simulation.inputs.set_incoming_alfven_voltage(
       1e4 * np.cos(np.deg2rad(grid.theta)), grid=grid, time=0.3,
   )
   simulation.evolve_to_time(
       2.0, output_interval=0.1, initialize_from_equilibrium=False,
   )
   fields = simulation.output_coefficients()
   simulation.save("radial-response")
   reopened = Simulation.from_directory("radial-response")
   reopened.evolve_to_time(3.0)

.. _gap-boundary-contract:

What does one-way coupling prescribe?
--------------------------------------

Hold the exterior reference fixed and allow the gap currents to
respond. Their magnetic field contributes to the total field at the
coupling sphere. Prescribing that total normal field would impose
an additional condition on the response. See :doc:`gamera_interface`
for how to prepare the incident field and generator voltage.

.. _full-impedance-acceptance:

The earlier dipole experiment
------------------------------

``DipoleGap`` compares a prescribed normal field with a dynamic
one. Its local impedance relates a tangential electric field to
a magnetic response. Neither option selects the common-current
formulation. The :doc:`gap_validation` study found sensitivity to
spatial resolution even when the time integration converged.
See :doc:`input_workflows` for the archived MAGE inputs.

.. _dipole-current-basis:

Connected currents
------------------

``DipoleCurrentBasis`` labels a connected segment of each dipole
line by its conserved flux coordinate and longitude. Its expansion
resolves a change in current density as the apex approaches the
upper sphere. The magnetic reconstruction has an independent
resolution. Refining one representation cannot establish convergence
of the other.

.. _gap-harmonic-junction:

Magnetic jump at the junction
-----------------------------

A sheet current produces a jump in tangential magnetic field.
In the independent ``dipole_junction`` calculation each adjacent
current-free region admits a magnetic scalar potential. The
potential may jump, while its normal derivative agrees on both
sides. This construction tests the field of the sheet alone.
The volume currents also contribute to the complete solution.

.. _igrf-inductive-mapping:

Independent non-dipole geometry check
--------------------------------------

Faraday mapping does not require a conserved longitude, a dipole, or a
particular spectral basis. For any regular **fixed** field-line chart,
let :math:`s` measure distance along a field line, :math:`i` index the transverse
coordinates and :math:`e_i=\mathbf E\cdot\mathbf X_i` be the electric
component along a coordinate displacement. Ideality and Faraday's
law then give

.. math::

   e_i(s_2)-e_i(s_1)
   =-\partial_t\int_{s_1}^{s_2}
     \mathbf b\cdot(\mathbf X_s\times\mathbf X_i)\,ds.

The two transverse labels need only be constant on each connected line.
One can use geographic launch coordinates and trace the real field, rather
than assume that geographic or magnetic longitude stays constant. The
full magnetic rate enters, including its curl-free contribution. Mapping
Cartesian E components unchanged would not implement this equation.
If the background or chart moves, the fixed-chart formula is insufficient:
the appropriate motional electric field must be included.

.. _spherical-exterior-storage:

Exterior magnetic energy
------------------------

A current distribution can store magnetic energy outside the
coupling sphere. The chosen magnetic continuation determines the
contribution of this energy to the inductance. It does not require
an exterior plasma trajectory. See :doc:`exterior_closure` for
examples of how an additional exterior response would change the
boundary conditions.
