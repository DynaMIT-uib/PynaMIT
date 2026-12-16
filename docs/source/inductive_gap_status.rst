.. _inductive-gap-status:

Checking a gap solution
=======================

Choose a quantity of interest before refining the calculation. Start
with the wind example in :doc:`inductive_gap_numerics`. It starts at
rest and applies a changing wind at fixed conductance. Save the result
and compare the reconstructed fields with the live ones.

Independent checks in the test suite
-------------------------------------

* **Current and geometry.** Check the area of both spheres and the
  signed current through both ends of each tube. In
  ``test_gap_footprints.py``, using approximate apex coordinates
  with a different field model fails a strict area check. The IGRF
  gap solver traces the field it uses.
* **Magnetic energy.** Compare the dipole solution with a separate
  integration in ``experiments/gap``. A tilted dipole with an octupole
  perturbation tests the geometry in a misaligned coordinate frame.
  See ``test_gap_inductance.py``.
* **Work and dissipation.** Compare magnetic energy, ionospheric
  heating and loss through the upper load against a known current
  distribution in ``test_gap_current_band.py``. The analytic example
  includes a sheet and a band of volume current near the separatrix.
* **Time dependence.** In ``test_inductive_gap_simulation.py`` an
  applied voltage starts a current and removing the drive permits
  free decay. Test incident magnetic forcing separately. A magnetic
  step preserves the total linkage when there is no voltage impulse.
* **Field recovery.** Compare fields reconstructed from a saved state
  with the live solution. Check the potential, the magnetic jump and
  the voltage along an ideal field line. See ``test_linkage_fields.py``
  and ``test_gap_potential.py``.

From a checkout with the test dependencies installed, run the checks
in small groups. The fallback setting selects bundled input histories.
Tracing still uses the specified magnetic model.

.. code-block:: console

   python -m pytest -q --backend numpy --data-source fallback tests/test_gap_footprints.py
   python -m pytest -q --backend numpy --data-source fallback tests/test_gap_inductance.py
   python -m pytest -q --backend numpy --data-source fallback tests/test_gap_current_band.py
   python -m pytest -q --backend numpy --data-source fallback tests/test_inductive_gap_simulation.py
   python -m pytest -q --backend numpy --data-source fallback tests/test_linkage_fields.py tests/test_gap_potential.py

Interpretation and limits
-------------------------

For a new driver check the wind and conductance between input points.
Refine current profiles, azimuthal order, the magnetic field expansion,
the upper voltage and time sampling separately. At fixed current space
increase the radial quadrature and compare voltages along individual
field lines. Then change the current space. These checks measure
different sources of error.

A finite jump across a sheet is compatible with continuous evolution
in time. Compare limits on the two sides and integrate the total
current in a band of fixed physical width, including any sheet.
Convergence of the total power gives no error bound on a local field
or a peak current. Pointwise convergence at the IGRF separatrix and
uniform control of transient loop errors remain open.

The checks above test the implementation and selected physical limits.
The upper load is a model assumption. No live magnetosphere is advanced
and no predictive accuracy against observations is implied.
