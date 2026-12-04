Independent endpoint-ribbon validation
=======================================

This bundle tests the corrected histories from
``../igrf_upper_work_audit_2026-10-14``. It does not replace them or
change the boundary laws. The reports deliberately retain a failed
necessary condition rather than promoting a discrete energy identity
to physical acceptance.

``cap-q8`` and ``closed-q8`` compare the upper-potential degree sequence
8, 12, 16 on the same independent ribbons. ``*-q12-s24`` refine the
ribbon and source integration of the degree-16 history. Each JSON has
signed endpoint electric fields, magnetic-flux rates, electric defects,
and provenance; each corresponding ``.maps.npz`` has the uncontracted
magnetic/source maps. Lengths are in 6371.2 km, magnetic fields in
30 microtesla, and electric fields in their product per second.

The cap line is (angle, apex longitude, leg)=(0.4,0.7,0), traced from
the upper sphere to the ionosphere. The closed line (0.8,1.3) is traced
from leg 0's ionosphere through its apex to leg 1's ionosphere.
Both test the actual non-axisymmetric IGRF chart. Coordinate labels
are not substituted for geographic latitude or magnetic longitude.

Reproduction
-------------

Use the repository runtime with ``PYTHONPATH=.:src:../kompe/src``;
these SciPy/IGRF reference integrals are an explicit CPU boundary.
The report options specify the complete numerical settings.
For example, from the repository root::

   python scripts/tools/check_igrf_ribbon_history.py \
     --geometry docs/validation/igrf_trace_audit_2026-10-13/geometry.npz \
     --history docs/validation/igrf_upper_work_audit_2026-10-14/transmission-q16-n16.npz \
     --region cap --leg 0 --angle 0.4 --longitude 0.7 \
     --order 12 --source-order 24 --segments 256 \
     --output /private/tmp/igrf-cap-ribbon-replay.json

For a closed line replace the region/angle/longitude by
``closed``, ``0.8``, ``1.3``. The leg argument is unused for a closed
line: both legs are necessarily included. ``--maps`` reuses a matching
saved map; it checks the coordinates and numerical options.

The controls are separate experiments:

* ``lower_control.py`` changes only the conditional lower smooth
  potential at the steady state. It is not a new coupled solution.
* ``current_control.py`` solves the coupled **steady** work equations
  in nested FAC/sheet spaces and their associated transmission/regular
  cap-potential spaces. Both load laws are unchanged. The highest
  source maps are integrated once and restricted exactly to the nested
  source functions. No measured ribbon defect is used as input.
* ``summarize.py`` records off-grid errors and quadrature controls,
  plus a separately labelled steady area norm on the existing work
  grid. Those work-grid samples are not independent off-grid probes.

There is no magnetic-energy assembly in the current-space steady
control. It must not be used as a substitute for dynamic validation.
The completed trajectory still needs independently controlled energy
with all cross terms, not a sum of component self-energies.
No density profile, exterior fluid state, smoothing, spectral filtering
or residual-dependent correction is introduced by these experiments.
