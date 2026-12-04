Experimental IGRF numerical calculations
========================================

This package holds shared calculations for the inductive-gap validation
experiment. It is **not installed with PynaMIT**, not a second Simulation
API and not a claim that the full IGRF model has passed validation. Use
it from the repository root with that root on ``PYTHONPATH``.

The roles are deliberately small in number:

* ``boundary_geometry.py``: scalar traces, physical surface gradients,
  current coordinates and boundary work moments on the field-line charts.
* ``boundary_work.py``: the sampled square root of the passive upper
  impedance, retaining small positive work without a formed Gram matrix.
* ``scalar_sources.py``: the saved lower scalar-source convention,
  footprint derivatives and transmission liftings.
* ``spectral_energy.py``: harmonic current/potential fields and their
  gap-plus-ball energy, retaining cross terms; current-to-tied-scalar,
  scalar-to-physical-trace and scalar-to-harmonic maps with adjoints;
  the equivalent surface-curl/Coulomb and positive surface-difference
  self-energy forms and their full-state composition with retained
  current coupling or a supplied complete toroidal current form.
  For magnetic samples along radius, separate the analytic potential
  of both normal traces and interpolate one solenoidal poloidal flux
  for the remaining field, energy and curl. Raw surface quadrature is
  not silently made symmetric or positive. Integration and rank are
  checked separately.
* ``current_harmonics.py``: reusable tube-current source integration,
  radial expansion and their matching adjoints. No dense unit-current
  field table is stored.
* ``closed_tube_currents.py``: smooth closed meridional currents, their
  ionospheric returns and an independent flux through their swept ribbons.
* ``prepared_arrays.py``: exact, read-only NPY backing for large CPU
  preparation arrays. This is regenerable scratch, not cached output
  fields or a new scientific state; callers own its lifetime.
* ``toroidal_energy.py``: current-source energy integrals on shells and
  through the gap, including volume FACs and separating sheets.
* ``boundary_checks.py``: independent surface curls, loops and steady
  boundary checks. Diagnostic differentiation is not the evolution scheme.
* ``energy_checks.py``: independent magnetic-volume energy/rate and
  boundary-power comparisons on the same saved trajectory.
* ``steady_voltage.py``: the independent steady, field-line-constant
  voltage reference and its load/current checks. Its substantive CLI is
  available with ``python -m experiments.igrf.steady_voltage``.

These are explicit NumPy/SciPy CPU benchmark calculations, with the
reference units and conventions stated in their functions. Import from
the owning module; there is no forwarding API or new state object.

The active direct-source assembly, commands, artifacts and implementation
guide remain in
``docs/validation/igrf_interface_transmission_2026-10-24/``. Some lower-level
numerical functions remain in ``scripts/tools/check_igrf_*.py``. Those are
live dependencies, not disposable output. The older audit commands still
perform substantive historical controls but no longer own these shared
functions. Frozen source snapshots must be used with their own matching
archived implementation when replaying old checkpoints.

Within that active assembly directory, ``surface_form.py`` owns the
joined scalar weak form and its factor. ``boundary_current.py`` owns
physical current-source maps and uncondensed boundary work.
``shell_current.py`` reuses those primitives for a toroidal shell-energy
form. ``coupled_energy.py`` composes the complete magnetic mass and
``coupled_work.py`` the two physical boundary laws on the same state.
``coupled_dynamics.py`` is the full-state validation workflow, with
its numerical temporal projection isolated in ``coupled_time.py``.
Their component tests do not establish full IGRF dynamic acceptance.
The numerical Poisson trial must not be confused with physical FAC
state coordinates or with a new exterior boundary condition.

The 7 November extraction changes locations, not numerical equations or
harmonic cutoffs. In particular, it does not resolve the remaining
current-energy tail or the off-test ribbon discrepancy. See
``docs/source/igrf_validation.rst`` for physical scope and acceptance status.
