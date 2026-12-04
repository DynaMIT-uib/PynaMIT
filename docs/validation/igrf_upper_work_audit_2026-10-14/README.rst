Upper-boundary integration and potential-space controls
======================================================

These experiments retain the fixed degree/order-13 IGRF, conductances,
one-way upper impedance and analytic velocity drive. They are not MAGE
data runs and do not enable the curved-gap production model. All histories
start at their own discrete steady state and use exact matrix-exponential
evolution at 0, 1, 5, 20 and 60 seconds.

The starting history is ``../igrf_work_audit_2026-10-14/regular-cap-q16.npz``.
It has 189 independent states, smooth potential degree 8, 23 independent
current coordinates, and six independent bounded cap-potential modes.

Controls
--------

``upper-q8-control``, ``upper-q12`` and ``upper-q16`` use upper observation
rules 8/24, 12/36 and 16/48 (angle order / longitude count). Every upper
work block and the affine drive are recomputed, not just the smooth
potential block. Source order 16 and 128 curve segments are held fixed.
The energy matrix, lower work and magnetic trial space are held fixed.

The original starting history used upper source order 24. Its original
upper samples are retained in ``upper-q8.loads.npz``; the source-order-16
samples are copied from the earlier curve audit to
``upper-q8-source16.loads.npz``. The separate ``upper-q8-control`` re-solve
isolates that source-order change before comparing observation orders.
No field map is silently relabelled as a finer calculation.

``conditional-qQ`` holds FAC and lower transmission potentials fixed at
the starting steady state. It solves only upper curl-free electric
closure in a requested harmonic space. These are conditional diagnostics,
not coupled histories or replacements for the upper boundary law.

``enriched-qQ-nN`` retains every old state and adds regular upper solid
harmonics through degree N. These fields continue unchanged below the
ionosphere and therefore add zero lower sheet current. Their self-energy
is analytic; all cross energies use Green's identity over the complete
gap plus lower ball. No volume integral is omitted: for these particular
potential test fields it is exactly a boundary integral. Old energy
entries retain their earlier quadrature uncertainty.

``broad-probes`` contains sixteen independent fourth-order spatial
stencils, on both upper legs at angles 0.05, 0.25, 0.65, 1.15 and apex
longitudes 0.7, 2.1. Source order is 24 and difference step 0.001. The
hardest first probe is independently recomputed in ``refined-probe`` at
source order 36, 256 curve segments and step 0.0005. No probe is used to
fit the solution. This spot check is not a uniform uncertainty bound.

Reproduction
------------

From the repository root, use the environment recorded by the preceding
work audit. Set ``PYTHONPATH=.:src:../kompe/src``,
``VECLIB_MAXIMUM_THREADS=1``, ``OPENBLAS_NUM_THREADS=1`` and
``OMP_NUM_THREADS=1``. Output paths must be new; scripts refuse to
overwrite an existing experiment.

Upper observation controls::

   python scripts/tools/check_igrf_boundary_work.py \
     --history docs/validation/igrf_work_audit_2026-10-14/regular-cap-q16.npz \
     --options docs/validation/igrf_grazing_audit_2026-10-14/loaded-n8.json \
     --geometry docs/validation/igrf_trace_audit_2026-10-13/geometry.npz \
     --probes docs/validation/igrf_curve_audit_2026-10-14/combined.probes.npz \
     --probe-options docs/validation/igrf_grazing_audit_2026-10-14/fresh-probes.json \
     --domain upper --order Q --longitudes L --source-order 16 \
     --output NEW/upper-qQ.json

For a fast exact re-solve, add ``--load-maps`` pointing to that control's
saved ``.loads.npz``. The actual observation points and weights are
checked. For Q=8, use the saved source-order-16 loads above.

Conditional upper closure::

   python scripts/tools/check_igrf_upper_space.py \
     --history docs/validation/igrf_work_audit_2026-10-14/regular-cap-q16.npz \
     --loads NEW/upper-qQ.loads.npz \
     --probes docs/validation/igrf_upper_work_audit_2026-10-14/broad-probes.json \
     --degrees 8 12 16 --output NEW/conditional-qQ.json

Coupled enrichment::

   python docs/validation/igrf_upper_work_audit_2026-10-14/resolve_upper.py \
     --history NEW/upper-qQ.npz --loads NEW/upper-qQ.loads.npz \
     --degree N --output NEW/enriched-qQ-nN.json

``prepare_probes.py`` records the independent quadrature and stencil.
Its default options reproduce the broad probes. Add
``--angles .05 --longitudes .7 --legs 0 --source-order 36 --segments 256
--step .0005`` to reproduce the single refined probe. Both commands also
require ``--geometry`` and a new ``--output``.

Source hashes identify the code present when a process started. Some
processes started before later diagnostic helpers and docstrings were
completed; their hashes are not relabelled. The final source archive and
explicit re-solves from stored maps provide a reproducible endpoint.

Upper grazing transmission
--------------------------

``transmission-*`` are the current corrected candidates; ``grazing-*``
are rejected preliminary controls, not accepted histories. The latter
added the whole transverse jump and double-counted the half already in
the particular Biot--Savart field. A separate analytic half-plane test
fixes that coefficient. No residual is used to fit it. The full local
derivation and current limitations are in ``docs/source/igrf_validation.rst``.

``resolve_grazing.py`` adds the regular harmonic potential needed for
tangential-E continuity at the actual upper grazing curve. It uses the
existing separating-sheet amplitudes and adds no independent states.
It recomputes full potential/current energy cross terms and upper work
before re-solving, retaining the old energy block's uncertainty.
The original lower current map is unchanged. Saved ``.checks.npz``
files contain the complete lifted magnetic fields for the independent
probes, not a correction to previously plotted residuals.

Run it with either the degree-8 work history or an enriched history::

   python docs/validation/igrf_upper_work_audit_2026-10-14/resolve_grazing.py \
     --history NEW/enriched-q16-n16.npz \
     --loads docs/validation/igrf_upper_work_audit_2026-10-14/upper-q16.loads.npz \
     --output NEW/transmission-q16-n16.json

For a fast replay, add ``--lift-maps`` with the matching corrected
``transmission-q16.maps.npz``. The observation points and the particular
field's half-jump contract are checked; the rejected ``grazing-*.maps.npz``
cannot be reused silently. Lower ``normal_coefficients`` in these
checkpoints retain only their original smooth-column diagnostic role;
they are not labelled as the total lifted current's projected trace.
The lower checks use direct sheet-current maps.

The summary script accepts all completed histories and explicit
``--compare COARSE.npz FINE.npz`` pairs. For the two hard near-grazing
spot checks, pass ``--refined-probes refined-probe.json
refined-opposite.json`` using their complete paths. Both were independently
recomputed at source order 36, 256 segments and half the difference step.
They change the corrected degree-16 defects by at most 3.03e-12 and
1.52e-10 B*/s. These are spot checks, not uniform uncertainty bounds.

Results and limits
------------------

The 16/48-rule maxima over sixteen upper probes and five physical times
are, in B*/s:

============ ====================== =====================
SH degree    Without transmission   With transmission
============ ====================== =====================
8            7.6033e-7              2.3039e-7
12           8.6032e-7              1.2999e-7
16           9.7052e-7              8.5884e-8
============ ====================== =====================

The degree-16 12/36-to-16/48 history change is 0.0247% in energy norm.
The old complete operators evaluated on the fine history differ by less
than 2.31e-8 of the absolute energy-rate/loss/drive-work scale. This checks
only the blocks varied here, not the old current-containing energy block.
The largest finite-area current discrepancy is below 0.0280% of peak
current; tested volume curl defects remain below 5.10e-6 of peak current.

The two-sided E limit now tends toward continuity in the tested approach,
and the broad upper error envelope improves with potential degree.
Individual points need not improve monotonically. The remaining errors,
lower-space refinement, full volume-electric/interface reconstruction and
complete independent energy uncertainty still prevent full acceptance.
No production Alfvén-loaded IGRF mode is enabled by this experiment.

``verify.py`` replays the degree-16 work, enrichment and transmission
solves from saved maps and requires exact equality of every saved array.
It then runs the focused tests, Ruff and a warnings-as-errors Sphinx
build, and archives the current audit/PynaMIT sources. The numerical
maps remain in this bundle; Kompe is supplied by the adjacent checkout.
``verification.json`` records results and hashes. An earlier
``verification-failure.json``, if present, records a failed verification
attempt and is not the final acceptance record. Reproduction of a new
experiment must use new output names, not overwrite these histories.
