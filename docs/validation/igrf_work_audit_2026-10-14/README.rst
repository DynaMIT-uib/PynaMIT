Lower work and bounded-cap potential audit
==========================================

``report.json`` is the summary. ``regular-cap-q16.npz`` is the newest
candidate history, not a fully accepted model. All runs use the fixed
2020 degree/order-13 IGRF and the analytic upper velocity drive from
the source-space experiment, not MAGE data. Source, observation, trial
space and energy refinements are deliberately distinguished.

The ``lower-q12`` and ``lower-q16`` controls change only the lower work
integral. Their ``loads.npz`` files retain the separately evaluated
current and potential maps. Their stored magnetic/volume samples still
belong to the earlier energy quadrature. The ``conditional-*`` files
hold the original FAC fixed and solve only the lower steady closure.
They are not new gap histories. ``broad-probes`` samples sixteen balanced
interior locations plus the two old lower probes; singular interfaces
are not tested by these interior samples.

``regular-cap-q12`` and ``regular-cap-q16`` additionally free six bounded
cap-potential combinations, refine the potential Green energy block,
and re-solve the complete steady/dynamic experiment. They retain all
current-containing energy terms. ``report.json`` applies the same
independent current-contour operators and energy comparison to the
selected history. It does not turn the discrete energy identity into
a physical energy-accuracy claim.

Reproduction
-------------

Run from the repository root in the PynaMIT scientific environment,
with ``PYTHONPATH=.:src:../kompe/src`` and one BLAS thread. The observed
environment was Python 3.12.13, NumPy 2.4.3, SciPy 1.17.1 and ppigrf 2.1.0.
Use a fresh output directory: drivers refuse to overwrite experiments.

For each ``Q,L`` pair ``12,36`` and ``16,48``::

    python scripts/tools/check_igrf_boundary_work.py \
      --history docs/validation/igrf_curve_audit_2026-10-14/combined.npz \
      --options docs/validation/igrf_grazing_audit_2026-10-14/loaded-n8.json \
      --geometry docs/validation/igrf_trace_audit_2026-10-13/geometry.npz \
      --probes docs/validation/igrf_curve_audit_2026-10-14/combined.probes.npz \
      --probe-options docs/validation/igrf_grazing_audit_2026-10-14/fresh-probes.json \
      --order Q --longitudes L --source-order 16 --output NEW/lower-qQ.json

The source and broader-probe controls are independent executable files::

    python docs/validation/igrf_work_audit_2026-10-14/source_check.py --output NEW/source-check.json
    python docs/validation/igrf_work_audit_2026-10-14/prepare_probes.py --output NEW/broad-probes.json

For the conditional solves, pass either the original probe NPZ/JSON
pair above or ``NEW/broad-probes.npz``/``NEW/broad-probes.json``::

    python scripts/tools/check_igrf_lower_space.py \
      --history docs/validation/igrf_curve_audit_2026-10-14/combined.npz \
      --loads NEW/lower-qQ.loads.npz --degrees 8 12 16 \
      --probes PROBE_NPZ --probe-options PROBE_JSON \
      --geometry docs/validation/igrf_trace_audit_2026-10-13/geometry.npz \
      --output NEW/conditional-qQ.json

The bounded-cap re-solve reuses these maps, not new magnetic integrals::

    python scripts/tools/check_igrf_regular_cap.py \
      --history NEW/lower-qQ.npz --loads NEW/lower-qQ.loads.npz \
      --geometry docs/validation/igrf_trace_audit_2026-10-13/geometry.npz \
      --probes docs/validation/igrf_curve_audit_2026-10-14/combined.probes.npz \
      --broad-probes NEW/broad-probes.json --output NEW/regular-cap-qQ.json

``summarize.py --output NEW/report.json`` rebuilds the summary from the
durable data next to that script. Reports preserve input/source hashes;
the accompanying source archive captures the final reproducing scripts.
Early runs precede comment/docstring clarifications and generalized
probe-metadata handling; their original hashes are not relabelled as current
ones. The final bounded-cap calculation is separately reproduced from
the saved maps and checked array-for-array.

Tests::

    pytest -q tests/test_igrf_tube_field.py tests/test_igrf_boundary_field.py \
      tests/test_igrf_source_solve.py tests/test_igrf_boundary_work.py

These are explicit CPU quadrature/reference experiments. They do not
change or claim fresh validation of the NumPy/JAX production evolution.
