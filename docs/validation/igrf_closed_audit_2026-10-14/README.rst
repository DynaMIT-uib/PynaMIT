Closed-line representation controls
===================================

These are coupled **steady** experiments, not time-dependent acceptance.
They retain the 2020 degree-13 IGRF, both passive boundary laws, net-current
balance and the existing transmission liftings. There is no fitted ribbon
correction, smoothing, singular-value truncation or changed physics.

The original degree-three state has a large closed-line endpoint defect.
Its Fourier spectrum in geographic apex longitude shows that the first
omitted current order dominates. Refining only the closed volume currents
is a useful isolation experiment, but does not provide matching cap and
separating-sheet modes. The complete control enriches those together.

Controls
--------

``longitude-q8`` appends closed current orders 4--8 at fixed radial degree
3, cap/sheet degree 3, and lower/upper magnetic-potential degrees 8/12.
The original source columns replay exactly. Its closed-region work-grid
error decreases from 85.90% to 46.66%; this is not acceptance.

``longitude-lower12`` additionally increases the lower potential degree
to 12; the closed error at longitude order 8 is still 44.34%.
``radial6-q8`` instead increases the closed radial degree to 6; it is
still 34.91%. These controls prevent attributing the remaining error
solely to missing closed longitude modes or to the lower SH degree.

``complete-longitude-q8`` refines the longitude order of the closed FAC,
both cap FACs, both separating sheets and their potential liftings
together. Radial degree remains 3. It uses the same 8-by-24 work rule.
The source maps are computed once at the maximum longitude order and
restricted exactly, not interpolated between trial spaces.

``offgrid.py`` evaluates the independently imposed lower boundary laws
on paired closed endpoints at unused Gauss nodes and longitudes shifted
by 0.137 radians. Source quadrature order is varied separately. These
probes do not supply equations to the solve. Their electric-field
comparison includes the actual chart Jacobian and ideality, not a direct
subtraction of Cartesian fields at different footpoints.

Reproduction
------------

Use ``PYTHONPATH=.:src:../kompe/src`` and the NumPy/SciPy audit runtime.
The maps are an explicit CPU quadrature boundary. Run from the repository
root; JSON options record the complete inputs and numerical settings::

   python docs/validation/igrf_ribbon_audit_2026-10-14/current_control.py \
     --geometry docs/validation/igrf_trace_audit_2026-10-13/geometry.npz \
     --maximum 3 --maximum-longitude 8 --longitude-orders 3 4 6 8 \
     --output /private/tmp/igrf-complete-longitude.json

Pass ``--maps`` with the saved complete map to repeat the solves without
reintegrating the sources. The simpler closed-only controls use
``scripts/tools/check_igrf_closed_space.py`` and the original degree-three
maps and states. Each completed control refuses to overwrite its result.

Source snapshots preserve the versions used by completed controls.
Changes to the experimental driver do not retroactively change the old
reports. No stored steady state contains a fabricated magnetic-energy
matrix or magnetic rate. Full dynamic acceptance still needs the entire
energy, including cross terms, and a newly solved trajectory.
