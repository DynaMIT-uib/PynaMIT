Consistent IGRF boundary work and same-trajectory validation
==========================================================

This is a fixed-2020-IGRF benchmark, not a MAGE-driven run or a claim
that every IGRF configuration is validated. The original physical laws,
conductances, prescribed drive, transmitted currents and separating
sheets are unchanged. Full acceptance remains false.

Completed causal diagnosis
-------------------------

The old angle 8-by-24 rule underintegrates degree-12 potential work.
The worst smooth-work generalized eigenvalues differ from resolved
values by about 60% below and 90% above. Equilibrating the linear solve
changes the endpoint electric field by less than 1e-9 relative.
Replacing only smooth work worsens the result: it is not a fix.

Integrating all lower work, including cross terms, reduces the
degree-12 independent closed-area error from 13.7849% to 6.2616%.
Refining upper work too gives 6.2585%. On the final 16-by-48 rule,
matched current longitude orders 8, 10, 12 give 6.23595%, 3.48964%,
1.90188% at shifted, unused observation nodes. With current order 12,
lower potential degrees 8 and 12 give 3.16727% and 1.90188%.
Thus the deterioration is explained and reversed, not suppressed.

Final same-trajectory outcome
----------------------------

``dynamic-fine-l48.npz`` is the final candidate in this study: current
order 3/12, lower/upper potential degrees 12/16, work rule 16-by-48,
energy degree 48, source rule 80-by-128, radial interpolation order 32
and energy radial quadrature 64. All ``*-fine.json`` physical checks
use this history or its explicitly identified energy-cutoff controls.

Maximum endpoint errors are 1.837% (cap) and 1.072% (closed). The four
finite-area current checks have errors below 3.14e-6 for the state and
2.63e-5 for its ODE rate. These are meaningful improvements, but
surface Faraday still fails: upper/lower-cap/closed-0/closed-1 defects
are respectively 45.93%, 4.04%, 13.36%, 15.95% of the non-initial
normal-rate time norm. Relative to E/r their sizes are 2.07%, 0.112%,
5.88%, 3.32%. Halving the spatial differentiation step agrees closely.

On identical histories, energy degrees 24 and 32 differ from degree
48 by up to 0.889% and 0.446%. At fixed degree 32, the independently
refined source/radial calculation changes energy by at most 8.9e-9
relative. That does not bound the remaining harmonic tail: direct
field comparisons on the ribbons still differ by 3--30% at degree 48.
Full dynamics/energy acceptance remains false. No result from an older
trajectory is used to override a failure of this one.

The next required spatial control must refine all affected boundary
work alongside the trial space. The degree-20 upper trial on the old
work rule is rejected, not interpreted as physical instability.

Method and reports
------------------

The dipole-inspired ``dipole_mu`` integration coordinate does not
replace the actual IGRF positions, field directions or Jacobians.
There are no singularity shifts, finite-width sheets, new boundary
conditions, regularization, discarded solver modes or fitted residuals.

Reports
-------

* ``smooth-control.json`` and ``mu-smooth-control.json`` isolate the
  failed smooth-block-only replacements. Their first row denotes the
  unchanged map calculation. Historical ``order=8`` labels in that
  row are not the resolution of subsequently supplied refined maps;
  inspect ``options`` and provenance. New driver output labels this
  case explicitly as ``unchanged source maps``.
* ``inner-only.json``, ``full-work-offgrid.json`` and
  ``lower-degree-m12.json`` isolate the lower-potential deterioration.
* ``matched-mu16-lower12.json`` and ``matched-offgrid.json`` contain
  steady re-solves and the independent closed-area sequence.
* ``energy-source-near-upper-control.json`` identifies underintegration
  in the first harmonic energy preparation: at r=1.4998 the analytic
  current j=B0 has relative errors 0.3611, 1.28e-6, 1.51e-7 for source
  orders 40, 80, 120. The original order-40 preparation is a diagnostic
  control, not certified energy.
* Files named ``coarse-energy`` retain those provisional histories.
  They must not be combined with later tests on different trajectories.
* ``upper-enrichment-work-check.json`` rejects upper degree 20 on the
  existing work rule: its smooth work has about 29% worst-mode error.
  Degree 16 has about 0.75%. Neither a successful algebraic solve nor
  a small energy identity removes this integration uncertainty.

Equations and independent checks
-------------------------------

``energy.py`` assembles gap plus lower-ball energy by harmonic
orthogonality and radial Green integration of the same continuous
sources. It squares the total field, retaining all cross terms.
Harmonic degree changes energy quadrature only; boundary and ribbon
maps remain unprojected. Histories start at the computed steady state
and use the existing smooth 20-second drive with exponential evolution.

``boundaries.py`` compares surface curl(E) from the actual boundary
laws with full ODE dBr/dt, at two fourth-order spatial stencil widths.
``check_igrf_ribbon_history.py`` independently compares both endpoint
laws with the line integral of the full ODE magnetic rate.
``currents.py`` compares magnetic circulation with independently
integrated volume and delta-sheet current, for both state and rate.
Potential circulation is zero analytically. ``field_control.py``
compares energy-quadrature fields with unprojected fields using exactly
the same saved amplitudes. No check uses finite time differences.

Small discrete energy residuals are algebraic checks. Independent
energy-cutoff, source-quadrature and physical-field comparisons remain
separate. Finite-area Ampere does not by itself establish electric
continuity on every interface or full distributional Faraday.

Reproduction
------------

Run from the repository root with ``PYTHONPATH=.:src:../kompe/src``
and a Python environment containing the declared project dependencies,
SciPy and ppigrf. Single-threaded BLAS was used. Each completed JSON
records options or source signatures and hashes. Output names must be
new: drivers intentionally refuse to overwrite completed experiments.

The geometry is
``docs/validation/igrf_trace_audit_2026-10-13/geometry.npz``.
Use ``docs/validation/igrf_ribbon_audit_2026-10-14/current_control.py``
with ``--maximum 3 --maximum-longitude 12 --longitude-orders 8 10 12
--order 16 --longitudes 48 --normal-degree 12 --upper-degree 12
--work-coordinate dipole_mu`` for the steady sequence.
``offgrid.py`` in the closed-audit directory uses ``--order 10
--longitudes 32 --maximum-longitude 12 --longitude-orders 8 10 12
--normal-degree 12`` for the independent observations.

``energy.py --degree 48 --radial-order 32 --source-order 80
--source-longitudes 128 --longitude-degree 12`` prepares reusable
energy sources. Supply ``--prepared`` and ``--maps`` to re-solve;
``--solve-longitude``, ``--normal-degree`` and ``--upper-degree``
describe the physical trial space, while ``--energy-degrees`` describes
the independent integration refinements. See saved options for each
specific history. Boundary, ribbon and contour maps can likewise be
prepared once and reused with ``--maps`` for multiple histories.

Large NPZ caches are local reproducible outputs, excluded from Git by
this directory's ignore file. JSON results, scripts, source snapshots
and test records are versionable. No cache or prior experiment was
deleted. No production feature gate was lifted.
