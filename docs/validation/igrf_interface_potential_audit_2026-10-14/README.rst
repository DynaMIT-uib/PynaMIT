Interface-potential validation audit
====================================

Experimental fixed-2020 IGRF benchmark, not the production Simulation
API or a MAGE validation. Full model acceptance remains false.

Current work has moved to ``../igrf_interface_transmission_2026-10-24``:
the geometry and scalar-source corrections now have a freshly solved
steady control with independent boundary checks. The dated results
below belong to preceding representations. Shared scalar, potential and
energy routines remain in use; older command-line experiments are not
the recipe for assembling the new geometry. In particular, do not
attach an old energy matrix or old source moments to the new work.

Independent energy repair, 2026-10-24
--------------------------------------

The unfinished scalar-normal energy checks were stopped: a Duffy
source rounded to its observation and divided by zero. They yielded
no accepted final result. The independent checks now integrate the
equivalent surface-current single-layer energy (1/r kernel), using
stable relative source offsets. No source shift or kernel softening
is applied. The saved trajectory and its equations are unchanged.
The exact failing IGRF observation now evaluates finitely; source
orders 12/16 differ by at most 1.575e-5 in its sampled vector potentials.
Analytic dipole energy and constant single-layer identities pass.
Full re-integrated energy evidence is still required.

``--checkpoint-dir`` on both independent-energy drivers saves complete
longitude blocks and rejects mismatched code, inputs or amplitudes on
resume. See ``docs/source/igrf_validation.rst`` for the derivation and
the distinction between this numerical repair and model acceptance.

The preceding 437-test focused CPU regression run passed. The completed
``single-layer-footprint-control-2026-10-24.json`` covers 512 closest
footprint probes on the actual geometry; the maximum l=0,1,2
single-layer identity error is 7.120e-7. The two repaired runs targeted
``current-green-surface-q8-n128-near12-2026-10-24.json`` and
``current-green-tests-q8-n128-near12-2026-10-24.json``. They were later
stopped to prioritize the rebuild, after running at observation order 8,
128 longitudes and near order 12. Checkpoints are under
``current-green-surface-checkpoints-2026-10-24`` and
``current-green-test-checkpoints-2026-10-24``. No final physical-energy
result from them was produced. Their 13 and 12 longitude checkpoints
are retained as old-trajectory evidence, not active jobs.

Combined energy candidate, 2026-10-24
-------------------------------------

The lower-energy assembly and both full-current integrations completed.
``joint-complete-energy-fine-2026-10-24.npz`` now combines them and has
been re-solved, retaining every coordinate and the unchanged loads.
Its SHA-256 is
``e214502431e3077972d1863dbc26a789c715dbbabff2aa9614f08598093e3a9f``.
The coarse comparison is ``joint-complete-energy-coarse-2026-10-24``.
The complete energy remains positive and numerically resolved. The
maximum coarse/fine state and rate changes are 1.701e-5 and 1.175e-4
in the fine physical energy norm, respectively. These measurements do
not bound lower-energy, boundary, current, or ribbon errors.

The replacement is over the entire current space: subtract precisely
``toroidal-retained-full-energy96`` and add the polarized directed
``toroidal-full-gap-r16-q16-n256`` integral. The discarded antisymmetric
part is a reported quadrature defect, not a physical constitutive term.
No eigenvalues or current directions are altered. Reproduce with a
fresh destination::

   audit_dir=docs/validation/igrf_interface_potential_audit_2026-10-14
   PYTHONPATH=.:src:../kompe/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
     python "$audit_dir/replace_toroidal_energy.py" \
     --history "$audit_dir/joint-physical-near-energy-q8-n128-near12.npz" \
     --retained-energy "$audit_dir/toroidal-retained-full-energy96.json" \
     --source-energy "$audit_dir/toroidal-full-gap-r16-q16-n256.json" \
     --output /private/tmp/igrf-combined-energy.json

Independent checks must use that output, not the old history. The
``complete-energy-fine-boundaries-2026-10-24``,
``complete-energy-fine-volume-currents-2026-10-24``,
``complete-energy-fine-normal-ribbons-2026-10-24`` and
``complete-energy-fine-current-ribbons-2026-10-24`` checks are complete.
The maximum sampled complete ribbon mismatch falls from 1.689% to
0.155%; the transient residual beyond the scaled initial steady defect
is at most 0.02753%. No error is subtracted from the physical solution.
``combined_energy_diagnostics.py`` reproduces that decomposition and
the trajectory comparisons. Local normal Faraday defects still reach
5.85%, so full validation remains incomplete.

``complete-energy-fine-volume-energy-2026-10-24`` reuses the separately
integrated coarse full-current form on the NEW trajectory. Only the
complete current-coordinate block is reusable; the old rate row and
column are excluded. The preliminary budget is below 1.83e-7 but still
uses finite lower harmonics. The independent complete scalar energy
and individual-test runs were stopped after the roundoff failure above;
do not treat that preliminary budget as their result.
The energy checks' new ``--toroidal-rule`` replaces (never supplements)
the toroidal part of their finite volume integral. Their physical
potential/poloidal cross terms remain intact. See the current status
in ``docs/source/igrf_validation.rst``; the earlier entries below are
development records, not the status of these new calculations.

``piecewise-steady-controls-2026-10-22.tar.gz`` preserves the current
audit implementation, relevant tests and explanation after the loop,
logarithmic-subspace and independent electric-reference checks. Its
SHA-256 is
``4ddaf2b317225902609aa3dd9ceee56ad89fa21f80aaaa942c4d4f55a7b8bd5e``.

Start with ``docs/source/igrf_validation.rst`` for the selected equations,
status and explanation of successes/failures. ``HISTORY.rst`` preserves
the preceding experiments; a successful older diagnostic does not
validate a newer trajectory.

For the CPU audit, set ``OMP_NUM_THREADS=1`` as well as the BLAS-specific
limits in the commands below. This environment's OpenBLAS 0.3.33 is
built with ``USE_OPENMP``: ``OPENBLAS_NUM_THREADS=1`` alone still reports
14 threads. Confirmed single-thread execution avoids oversubscription
when independent checks run together; it does not change the equations.

Independent toroidal-current energy, 2026-10-23
----------------------------------------------

``current_toroidal_energy.py`` evaluates the toroidal magnetic energy
directly from conserved radial current flux on spherical integration
surfaces. This is integration through the physical gap, **not radial
transport of FAC**: the volume currents and separating sheets retain
the original traced field-line geometry and amplitudes.

On each sphere, ``-Delta_S psi = j_r`` and
``b_T = -n cross grad_S psi`` in the audit's mu0=1 units. With
``dI = j_r*dS``, the energy Gram per radial interval is the double
current-flux integral with kernel
``-(log(1-n.m)-(log(2)-1))/(4*pi)``. There is no extra radius-squared
factor. The complete source's net current is reported, never repaired
by separately subtracting the volume or sheet means. All four directed
volume/volume, volume/sheet, sheet/volume and sheet/sheet pairings remain.

The periodic source integral subtracts a known logarithm and integrates
its Fourier coefficients analytically. The remainder uses periodic
quadrature, including the analytic coincident-curve limit. The volume
source-angle integral splits at the observation curve; the two cap
panels resolve the actual grazing scale. Neither operation changes the
physical kernel, smooths a sheet, adds a width, or fits a magnetic field.
Geometry, source-angle, longitude and radial convergence remain distinct
requirements. Quadrature differences are not rigorous upper bounds.

Exact ring/Fourier examples, an independent adaptive integral on a
distorted nonuniform curve, a volume-plus-sheet example with nonzero
cross energy, conserved shell-current moments and the full dipole
``j=B0`` solution are covered by ``tests/test_igrf_toroidal_energy.py``.
For the dipole, the independent field ``b_phi=sin(theta)/r^2`` gives
``H_T(r)=8*pi/(3*r^2)``; orders 6, 10 and 14 reduce the relative error
from 3.61e-7 to 2.59e-8 to 2.14e-9. The final 155-test NumPy/fallback
current and spectral-energy regression run passes. This does not exercise the
production JAX path or establish full-model acceptance.

``toroidal-source-shell-r1p25-*`` records the initial single-sphere
comparisons on the unchanged old history. The subsequent
``toroidal-source-gap-*`` runs use the cap-split rule and integrate
through the gap. Current tests 299/324 and the saved t=1 magnetic rate
are contracted before integration. Finite harmonic comparisons use
independently reintegrated source moments; they are not the saved
Chebyshev interpolation. Reproduce the coarse full-gap check to a fresh
destination::

   audit_dir=docs/validation/igrf_interface_potential_audit_2026-10-14
   PYTHONPATH=.:src:../kompe/src OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
     python "$audit_dir/current_toroidal_energy.py" \
     --history "$audit_dir/joint-piecewise-energy-q8.npz" \
     --radial-order 8 --order 12 --longitudes 128 \
     --degrees 32 64 --moment-order 48 \
     --output /private/tmp/igrf-toroidal-energy.json

This audit does not alter H or re-solve a trajectory. A future correction
must replace the old toroidal form over the **entire current space**,
subtracting exactly the contribution already assembled. Correcting only
the displayed test rows would not be a physical energy assembly. The
potential/poloidal energy, boundary equations and ribbon reconstruction
still require their separate same-trajectory checks.

The completed selected-field comparison is
``toroidal-source-convergence-2026-10-23.json``. It measures the
source-space minus saved degree-96 test/rate pairings as
``[+0.00526852248, -0.00484399550]`` in the saved complete-field norm.
The maximum angular quadrature change is 6.88e-6; radial changes are
3.88e-7 and 1.78e-8. These are measured sensitivities, not rigorous
remainder bounds. ``saved-toroidal-radial-controls-2026-10-23.json``
shows why matching the radial rule matters: the finite harmonic
integral converges more slowly radially than the complete Green form.
At the SAME radial rule, direct and saved interpolated moments agree
within 1.74e-11. Thus interpolation does not explain the measured
energy discrepancy. The archive
``toroidal-source-check-sources-2026-10-23.tar.gz`` preserves those
source-space checks and code (SHA-256
``dd547580b871941fe2b92aaa794f99c7bff90b8c41c5651797b8c1545fbd0955``).

``--all-currents`` now saves every directed current pairing to NPZ,
while its JSON retains small diagnostic blocks, net currents and the
unrepaired symmetric-part spectrum. It does not re-solve. The native
radial profiles are contracted before longitude evaluation, preserving
all source columns. The full-column benchmark changes by 1.89e-16
relative, and the order-12/128-longitude 523-current single-sphere
assembly reproduces independently contracted test/rate fields within
3.29e-16 in the complete-field normalization. The order-4 timing
benchmark is underresolved and indefinite, **not a candidate energy
matrix**. The subsequent 27 current-energy tests pass, including a
storage test: only shared source curves remain cached. Single-use
split-rule arrays are released immediately. The full single-sphere
matrix is bitwise identical before and after this cache change.

Full-gap matrices ``toroidal-full-gap-r16-q12-n128`` and
``toroidal-full-gap-r16-q16-n256`` restarted with the verified
single-thread setting. Earlier runs were interrupted without completed
outputs, including inadvertent duplicates identified during process
inspection. The first coarse sphere then took 20.48 s rather than
576.8 s during oversubscription. This is a scheduling comparison,
not an intrinsic algorithm speedup. Their positivity, refinement and
directed reciprocity must be checked over the full current space.
The coarse calculation finished in 284.61 s; the fine one is running.
Neither replaces anything in ``joint-physical-near-energy-q8-n128-near12``.

``toroidal-full-coarse-diagnostics-2026-10-23.json`` records the
coarse full-current checks and their executable reproduction. Its
symmetric part is positive, with eigenvalue range [1.49e-7, 3.74668],
and directed reciprocity defect 2.36e-7 relative to the matrix norm.
It reproduces the independently contracted three-field calculation
within 2.35e-16 in the complete-field normalization. However, positivity
is not accuracy: subtracting the retained harmonic form gives a
minimum eigenvalue -1.78e-5. Relative to the saved complete-field metric
restricted to current-coordinate directions, the difference spans
[-0.001695, 0.619007]; reciprocity in that metric is 0.000603. These are
not bounds on states with compensating free potentials. An exact
source form minus its exact harmonic projection would be nonnegative;
the negative tail therefore needs finer quadrature and interpolation
checks. It is not clipped, and the coarse form is not accepted yet.

``retained_toroidal_energy.py`` recovers exactly the finite toroidal
form that must be subtracted before a full-source replacement. With
P radial polynomial coefficients, ``r^4*j_r_i*j_r_j*dr`` has degree
2P+7 in ``sqrt(R-r)``, so P+4 Gauss nodes integrate it exactly up to
roundoff. Continuity-Hermite interpolation doubles P. The driver
verifies that the original pre-Hermite energy rule was also exact,
then retains every harmonic and current coordinate. It decompresses
one band to an owned temporary disk array and integrates small harmonic
batches; it does not hold the complete multi-GB source array in memory.
No potential/poloidal contribution or lower-ball energy belongs in
this subtraction. The driver only prepares a form, not a new history::

   audit_dir=docs/validation/igrf_interface_potential_audit_2026-10-14
   PYTHONPATH=.:src:../kompe/src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
     python "$audit_dir/retained_toroidal_energy.py" \
     --history "$audit_dir/joint-piecewise-energy-q8.npz" \
     --output /private/tmp/igrf-retained-toroidal-energy.json

``toroidal-retained-full-energy96`` stores the recovered 523-current
form and each disjoint harmonic band. Its contractions with current
tests 299/324 and the old t=1 rate agree with the separate radial
control within 4.68e-15 relative to their retained-energy norms.
Subtracting it from the saved particular-current energy leaves the
poloidal-plus-lower-ball form with eigenvalue range
[-3.45e-15, 0.283313]; the small negative roundoff is reported, not
clipped. The latest 32 toroidal/current tests pass, including exact
radial polynomials and the disk-backed preparation path.

``toroidal-runtime-and-retained-controls-2026-10-23.json`` preserves
these comparisons and the thread-setting checks. The final source
and test archive is ``toroidal-full-current-sources-2026-10-23.tar.gz``,
SHA-256
``f17e264ca0aba4b425d109e8d26e9b6491fc20d72e0cf6db53f5ecdae0dc54d8``.
The completed 155-test regression report is
``toroidal-complete-regressions-2026-10-23.xml``.

Green-assembly performance, 2026-10-23
--------------------------------------

The first full physical-near assembly was interrupted after reporting
1025/40960 near observations and no completed trajectory. Its source
interpolation dominated the runtime. The optimized path retains every
source Fourier mode, Hermite piece, footprint trace, native harmonic,
regional potential and quadrature node:

* Real cosine/sine contractions replace complex Fourier contractions
  for real fields, including the even-grid Nyquist cosine.
* A LinearMap adjoint contracts kernel weights with Fourier/radial
  interpolation weights before expanding the current-source columns.
* Free potentials retain pointwise Taylor subtraction. Using an
  adjoint for those strongly cancelling columns amplified summation
  roundoff to a few parts per million after their coordinate map;
  that all-adjoint variant was not selected.
* A near patch evaluates only source legs that are actually used.

``green-assembly-baseline.json`` and ``green-assembly-optimized.json``
measure the same eight off-grid/near-footprint observations, both legs,
and all 2907 raw columns of the unchanged candidate: **50.30 -> 11.17 s**.
The actual mapped remainder-action difference is 1.20056e-11 relative;
contractions with the four saved dynamic rates differ by at most
1.98217e-9 relative. Raw free-potential actions are unchanged in this
comparison. Timings are an eight-point benchmark, not a full-run ETA.
Matching NPZs preserve the actions and ``.prof`` files the profiles.
Reproduce to a fresh destination::

   audit_dir=docs/validation/igrf_interface_potential_audit_2026-10-14
   PYTHONPATH=.:src:../kompe/src VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
     python "$audit_dir/benchmark_surface_energy.py" \
     --history "$audit_dir/joint-piecewise-energy-q8.npz" \
     --reference "$audit_dir/green-assembly-baseline.npz" \
     --output /private/tmp/igrf-green-assembly-benchmark.json

``green-assembly-benchmark-sources-2026-10-23.tar.gz`` preserves the
benchmarked numerical source and results, SHA-256
``c413abeace9ea10667408ec5ca3646b70d438943c0522485c3c12ef7b195a774``.
The older baseline source is in ``scalar-energy-bound-sources-2026-10-23.tar.gz``.
The subsequent checkpoint guard additionally records NumPy/SciPy
versions and hashes all Kompe source files; it changes no quadrature.

The full candidate has restarted with ``--checkpoint-dir``. Each
completed longitude is saved atomically with its observation indices.
Resume requires the same manifest of inputs, quadrature settings,
numerical source code and dependency versions. Partial files are not
loaded. These are reusable integrals, not independent acceptance
evidence. The complete matrix, trajectory and matched physical checks
are still pending. The 336-test regression run, final 118-test
boundary/interpolation run and checkpoint test all passed.

Quadrature and independent steady tests, 2026-10-23
--------------------------------------------------

The near/far Green split now selects physically close panels rather
than just adjacent chart cells. Complementary smooth longitude weights
replace the hard cut; no physical kernel, source or interface is
changed. ``normal_action_control.py`` checks exact harmonics and C1
log-curvature fields on the actual traced sphere. It records directed
pairings before symmetrization. Reproduce with a fresh destination::

   audit_dir=docs/validation/igrf_interface_potential_audit_2026-10-14
   PYTHONPATH=.:src:../kompe/src VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
     python "$audit_dir/normal_action_control.py" \
     --geometry "$audit_dir/geometry-regular-fine.npz" \
     --order 8 --longitudes 64 --near-order 12 \
     --output /private/tmp/igrf-green-control.json

The lower-cost ``--sampled --intervals 12 --order 12 --longitudes 128``
variant tests four near-footprint points; it does not compute reciprocity
or a global error bound. Its results are in
``physical-near-smooth-probes.json``. Refining only the distant rule
while holding the near order fixed does not establish convergence.
``physical-near-high-degree-probes.json`` includes its executable
reproduction source and tests degree 24, orders m=0, +/-6, +/-12,
+/-24, at those four locations. Near orders 12/20/28 all give a
maximum relative error below 1.39e-7 with the same outer rule.
The completed whole-surface joint refinement 4/32/4 -> 6/48/8 ->
8/64/12 (outer order/longitudes/near order) reduces norm-scaled
reciprocity from 1.07e-3 to 5.95e-5 to 1.22e-5. This supports the
quadrature correction, not a new trajectory's energy certificate.

``steady_work_check.py`` evaluates a different residual: work against
conserved closed-line FAC tests outside the solved current space. The
first six tests are retained P0/P1 controls; the other nine use three
compact C2 radial profiles and longitude modes 0, cos(1), sin(1).
Their support excludes the equator and separating footprint, so no
new singular sheet source or interface law is introduced.

For endpoint flux moments F_lm and unit-sphere harmonic norms N_lm,
the test scalar coefficients are F_lm/[l(l+1) N_lm], since
``-Delta_S psi = j_r``. Contracting these with the independent moments
``integral grad_S(Y_lm).E dS`` gives the virtual work. The reported
normalization is ``||K_test||_L2 ||E_t||_L2``, not a pointwise field
error. The saved electric field is never projected or changed; only
the diagnostic test current is approximated by the harmonic cutoff.
Analytic dipole fluxes, gradient work and zero work against a rotated
gradient are covered by a regression test. Reproduce with::

   PYTHONPATH=.:src:../kompe/src VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
     python "$audit_dir/steady_work_check.py" \
     --history "$audit_dir/joint-piecewise-sources.npz" \
     --degrees 32 48 64 --orders 16 24 --source-orders 20 32 \
     --longitudes 192 --output /private/tmp/igrf-steady-current-work.json

The potential-only out-of-space residual is separately reproducible
from ``piecewise-closed-potential-k4.npz``,
``piecewise-closed-potential-k4-q32.npz`` and
``piecewise-closed-potential-k5.npz``. Let M=(D+D.T)/2,
C=(Dpn+Dnp.T)/2 and
S=(Dnn+Dnn.T)/2-C.T solve(M,C). On the original steady state x, use
r=Dnp x-rhs and report ``sqrt(r.T solve(S,r)/(x.T D x))``. The Schur
complement removes the added tests' overlap with the retained tests;
no eigenvalues are clipped or directions discarded. It gives
2.27114115e-6, 2.27114111e-6 and 2.98043617e-6, respectively. These are
potential tests only, not additional FAC or interface tests.

None of these diagnostics re-solves a trajectory or certifies the
full IGRF model. Full boundary, current, ribbon and energy acceptance
must still refer to the same re-solved history.

Direct current work and directed energy checks, 2026-10-23
---------------------------------------------------------

The same additional closed-line FAC tests can now be evaluated without
a diagnostic harmonic cutoff. ``steady_work_check.py --direct`` uses
the complete surface Green gradient, both signed physical endpoints,
and source quadrature split at each compact-profile join. This changes
neither the saved electric field nor the model's current space::

   audit_dir=docs/validation/igrf_interface_potential_audit_2026-10-14
   PYTHONPATH=.:src:../kompe/src VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
     python "$audit_dir/steady_work_check.py" \
     --history "$audit_dir/joint-piecewise-sources.npz" --direct \
     --orders 8 --source-orders 16 20 --longitudes 64 \
     --output /private/tmp/igrf-direct-current-work.json

The reported current Gram retains all cross terms. Its dual norm is
the norm of the electric field projected into this finite current-test
span, divided by the tangential electric L2 norm. It is invariant under
invertible combinations of the tests; small individual work values
alone need not imply a small dual norm. No eigenvalue truncation or
regularization is used. Neither norm is a bound on every missing mode
or a pointwise electric-field error.

Analytic dipole current continuity checks all five axisymmetric profiles,
including off-support probes. A separate rotation test checks the
cosine/sine components. The original harmonic route remains useful for
an independent comparison of truncation, not as the definition of the
direct test fields.

Close to an interface, the physical-distance subdivisions refine only
the vertex triangles of a Duffy rule. Distant longitude rectangles do
not need the same tiny transverse strips. Physical source joins still
split the entire source interval. This avoids redundant distant work,
without a kernel shift, source cutoff or smoothing scale.

``surface_energy_check.py`` now also records both directed state/rate
pairings and their difference in the complete magnetic-field norm.
Its previous remainder-relative reciprocity diagnostic remains labelled
separately: a small remainder is not the whole energy. The roundoff-size
initial rate is not a useful relative dynamic-error scale. Reproduce
the independently contracted check with::

   PYTHONPATH=.:src:../kompe/src VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
     python "$audit_dir/surface_energy_check.py" \
     --history "$audit_dir/joint-piecewise-energy-q8.npz" \
     --order 4 --longitudes 64 --near-order 8 --split-harmonics \
     --boundary-checks "$audit_dir/piecewise-boundaries.json" \
     --output /private/tmp/igrf-directed-state-rate.json

Keep the analytic harmonic subtraction when integrating these fields.
It is not a physical filter. With c the raw native coefficients from
``lower_potential_coefficients`` and
``w_l = a*4*pi*l*(l+1)/(2*l+1)^2``, compare ``sum(w_l*c_l^2)`` with
the complete squared magnetic norm. On the saved rate at t=1 this ratio
is 3.31e6: the native and regional contributions strongly cancel.
Integrating their large energies separately to save harmonic evaluation
would amplify quadrature error. Contracting the physical remainder
before integration preserves that cancellation.

These are diagnostic contractions on the unchanged history, not a new
matrix or re-solve. Changing its energy cannot fix the independent
steady equation ``D x = -f``. Completed numerical results and unresolved
checks are summarized in ``docs/source/igrf_validation.rst``.

``direct-current-and-pairing-sources-2026-10-23.tar.gz`` preserves the
implementation, tests and completed reports (not the large input NPZs).
Its SHA-256 is
``5157efaf53233515557a864865cd62560cab9ea4535986c79c446a4011f1f72a``.
The archive also includes the exact ``surface_energy.py`` used by the
vertex controls and the 64-longitude contraction, before its docstring-only
update; its recorded hash is verified when packaging it. The older
full-strip implementation remains in the preceding source snapshots.
Three expensive refined direct-work attempts were interrupted and
restarted with vertex-only grading; they produced no completed report
and are not validation evidence. Completed reports are never overwritten.

Completed energy comparison and matched probe repair, 2026-10-23
----------------------------------------------------------------

The 64-longitude state/rate contraction completed. It changes total
energy by less than 8.72e-10 relative to the 32-longitude result, and
dynamic pairings by less than 5.03e-9 of the full state/rate norm. The
comparison also includes vertex-only instead of full-strip grading;
the preceding manufactured controls isolate that optimization.
Both still use outer order 4 and near order 8, so this is not a bound
on their unrefined quadrature directions. ``physical-near-whole-energy-volume.json``
repeats the finite-gap/ball radial integral and combines it with both
corrected surface checks and independent boundary work. Its maximum
absolute-budget residual is 3.562e-6, not the older 1.84e-8. Every
report refers to the unchanged ``joint-piecewise-energy-q8.npz``.

Potential and current tests can share one independent Green integration.
``current_energy_check.py`` puts lower tests first, then current tests,
and records the sector of each column. If energy-minimizing potentials
are requested, they are added only to the current columns; no current
amplitude changes. The original pure-sector commands remain valid::

   PYTHONPATH=.:src:../kompe/src VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
     python "$audit_dir/current_energy_check.py" \
     --history "$audit_dir/joint-piecewise-energy-q8.npz" \
     --lower-indices 0 1088 1284 1431 1529 --current-indices 299 324 495 \
     --degrees 96 --orders 64 --green-order 104 --work-orders 32 --longitudes 256 \
     --surface-order 4 --surface-longitudes 32 --surface-near-orders 8 \
     --output /private/tmp/igrf-joint-magnetic-tests.json

``individual-energy-run-source-2026-10-23.tar.gz`` preserves this run's
driver before its docstring-only formatting correction. The full
numerical dependencies remain in the preceding source archive.

The separate normal/ribbon evaluator now also grades neighbouring-chart
vertex triangles using their actual physical separation. Its source
panels, fields and kernel are unchanged. The before/after native-harmonic
controls in ``normal-neighbour-panel-control-before.json`` and
``normal-neighbour-panel-control-after.json`` embed their executable
source and record input hashes. Improvements at the selected moderate
footprint distances do not imply monotone convergence arbitrarily close
to the interface. Repeat the actual saved normal/ribbon checks with::

   PYTHONPATH=.:src:../kompe/src VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
     python "$audit_dir/trace_projection_check.py" \
     --history "$audit_dir/joint-piecewise-energy-q8.npz" \
     --checks "$audit_dir/piecewise-boundaries.json" --orders \
     --normal-orders 12 20 --ribbon-source-orders 8 12 --longitudes 192 \
     --output /private/tmp/igrf-physical-near-normal-ribbons.json

That actual-history repeat has completed. Recombining its lower integral
with unchanged same-history current/upper contributions leaves the maximum
full-toroidal ribbon discrepancy at 1.6892934%. The new electric vector
changes by at most 1.07e-9 of its local electric scale. The report
``physical-near-recombined-current-ribbons.json`` records the reused
integrals explicitly and embeds the recombination source; it is not a
new current-convergence run or a new trajectory.

``complete_test_pairings`` in ``current_energy_check.py`` replaces the
lower free-space form at each volume integral's own cutoff. It records
both directed pairings and prevents using the old full-cutoff-only
``correction`` array on a smaller volume band. The helper does not
estimate an omitted tail. ``piecewise-test-cutoff-budget.json`` embeds
its executable recombination of the earlier same-history reports.
Current-test and lower-test increments from cutoff 64 to 96 are
2.322e-3 and 4.956e-6 respectively, in their assembled test/rate norms.
The common complete lower Green form cancels in these increments.
The degree-96 residuals are unchanged by this reporting correction.

The old ``trace_energy_band.py`` projects the original analytic lifting,
not the newer conforming scalar. It now rejects conforming histories;
``refine_energy.py`` also compares their stored source values, slopes,
grids and interface traces before accepting a reusable band. A future
contracted-field tail check must project the actual saved scalar and
retain the potential/current cross terms. No invalid band was run in
this round.

The joint individual-energy check at outer order 4, 32 longitudes and
near order 8 has completed in
``physical-near-individual-tests-q4-n32-near8.json``. Its running source
predated the new complete-pairing reporter; the explicit recombination
is ``physical-near-individual-tests-complete-q4-n32-near8.json``, with
embedded source and hashes. Five lower-test and two cap-current
residuals reach 9.638e-4 and 2.051e-4 respectively in the assembled
test/rate norm; reciprocity differences are 4.932e-6 and 2.171e-7.
The harmonic and bounded-cap controls remain below 2e-11. Neither has
a lower scalar remainder; coordinate 495 was previously mislabeled as
a sheet control. The earlier small
symmetrized residuals do not survive the better-directed integral.
The outer-6/near-12 repeat is complete with the same tests, states and
rates. Reciprocity improves to 2.951e-7, but the maximum normalized
equation residual remains 9.766e-4. This is not a corrected trajectory.

The independent ``scalar_difference_check.py`` now tests the full
lower scalar of one retained test and one actual magnetic rate. It
includes tied lifting values, slopes and interface traces; no harmonic
split or tangent subtraction enters the scalar-difference energy.
It records a separate directed normal pairing and flux, and saves
observation integrands. Example (use a new output destination)::

   PYTHONPATH=.:src:../kompe/src VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
     python "$audit_dir/scalar_difference_check.py" \
     --history "$audit_dir/joint-piecewise-energy-q8.npz" \
     --lower-index 1284 --time-index 1 --order 2 --longitudes 16 \
     --source-order 8 --source-longitude-order 24 \
     --output /private/tmp/igrf-scalar-difference-q2-n16.json

This is a deliberately coarse first observation rule, not acceptance.
Refine both observation directions and source order independently.
Use ``--probe closed 1.3 2.4 0 --probe cap 0.05 2.4 0`` for the
two selected source checks; probe completion is not a whole-sphere
integral. The scalar fields are normalized by their assembled full
magnetic norms; ``field_scales`` restores the original units. No
trajectory is changed or inferred from agreement of two diagnostics.

Both completed order-2 checks (16 and 32 longitudes) are too coarse.
``lower-energy-independent-confirmation.json`` compares them with the
two normal-action rules and independently evaluated spectral-tail
bounds. The latter exclude the old saved lower-energy pairing by a
wide margin; ordinary moment refinement is much smaller than that
discrepancy. They also exclude the coarse scalar-difference values.
``scalar-observation-moments*.json`` and ``scalar-spectral-bound-*.json``
embed their reproduction source and commands; matching spectral NPZs
contain the actual coefficients and scalar/gradient Grams. The first
order-12 spectral attempt is explicitly rejected for a negative
Parseval remainder, not reported as an accepted bound.

The controlled matrix rebuild is running as
``joint-physical-near-energy-q8-n128-near12``. It changes only lower
energy integration, preserving sources, interfaces and load laws.
It was restarted after the performance correction described above::

   PYTHONPATH=.:src:../kompe/src VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
     python "$audit_dir/surface_energy.py" \
     --history "$audit_dir/joint-piecewise-energy-q8.npz" \
     --order 8 --longitudes 128 --moment-order 32 --near-order 12 \
     --checkpoint-dir /private/tmp/igrf-physical-near-checkpoints \
     --solve --output /private/tmp/igrf-physical-near-energy.json

No full-model acceptance follows from this candidate. Its matrix,
trajectory, independent equations and interfaces still need checking,
and the separate toroidal FAC-energy tail is not changed by this run.

The historical ``maximum_reciprocity_defect`` field in the saved
surface-energy assembly means final matrix symmetry AFTER polarization.
It is not the independent Green reciprocity test, and is not stale
inherited evidence. That test is the unsymmetrized
``normal_action.relative_reciprocity_defect``. Future assemblies call
the first quantity ``assembled_matrix_symmetry_defect`` to prevent
that confusion. Historical report files are not rewritten.

``directed-energy-and-neighbour-sources-2026-10-23.tar.gz`` preserves
the audit sources, relevant tests, documentation and completed reports
from this round, excluding the large NPZ inputs and the pending finer
calculation. SHA-256:
``5ad37155eb955e778da9b04d7ce2438a31b4bc47d434038e27d188632c9c2fbb``.
It also preserves the exact run-time source for the matched normal
control before its comment-only edit, verified against the report hash,
and the earlier joint-test driver before complete-pairing reporting.

Piecewise source correction, 2026-10-22
--------------------------------------

The regenerated source table is complete. The global degree-47
Hermite candidate still fails near the footprint and was not evolved
(``graded-paired-interface-control.json``). The corrected piecewise
representation preserves the same scalar/slope samples, shared scalar
traces and physical sheet-current jump. Its polynomial joins are
included in the subsequent work, moment and Green integration rules.

The new controls are ``piecewise-paired-interior-control.json``,
``piecewise-interface-equation-control.json``,
``piecewise-paired-domain-control.json`` and
``piecewise-paired-domain-step-control.json``. They test the original
saved states/rates, not a new trajectory. They are summarized at the
front of ``docs/source/igrf_validation.rst``. No energy or ribbon
certificate is transferred from that old history.

``joint-piecewise-sources.npz`` is the completed work/moment preparation,
not a trajectory. Its moment orders 32/40 agree to 5.83e-14 relative
difference; its lower work integrates every piece separately and
retains both Hall cross directions. ``piecewise-steady-work.json``
independently checks the new steady solution: the lower retained
free-potential dual-work residual is 1.81e-8 at both work orders, and
the upper residual falls to 6.08e-9. This does not test local Faraday
or dynamics.

The matching full energy and ``joint-piecewise-energy-q8.npz`` re-solve
are complete. Its eight ``piecewise-*`` same-history reports are also
complete, but do not establish full acceptance. The current status and
remaining reciprocity, local boundary and ribbon errors are summarized
at the front of ``docs/source/igrf_validation.rst``.

The broader steady tests expose a separate unresolved boundary-space
error. ``piecewise-steady-local.json`` and
``piecewise-steady-interface.json`` use the new steady solution,
not an older history. The direct source substitution in
``piecewise-steady-direct-sources.json`` leaves its residual curl
essentially unchanged at four checked endpoints. A small retained
work residual therefore does not establish local closure.

``piecewise-closed-potential-k4.json`` is a coupled steady refinement,
not a trajectory: it adds four radial knots and retains every current
and upper-boundary coordinate. Both solutions are evaluated on the
same rings. The refined source load is the same scalar/gradient
representation as the new work preparation, including all joins.
Use ``boundary_current_check.py --steady-only --steady-refinement``
to check this saved refinement on independent domain/interface probes.
The checker validates the preparation and refinement hashes and
does not allow a steady refinement to replace a dynamic history.

The five-knot refinement and order-32 repeat are complete. Domain
checks still show a nonuniform steady curl error, despite small field
changes and negligible work-quadrature changes. The source-order
32/48 check at the worst domain locations confirms that fresh Green
sources do not remove it. See the current validation document for
the scales and numbers; these steady controls are not accepted
replacement trajectories.

The latest independent steady controls also test finite-loop
circulation (without electric differentiation) and isolate the effect
of free logarithmic curvature. Their results and limitations are at
the front of the validation document. Neither changes the saved
energy assembly or certifies the dynamic model. Reproduce the loop
test with a fresh destination::

   audit_dir=docs/validation/igrf_interface_potential_audit_2026-10-14
   PYTHONPATH=.:src:../kompe/src VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
     python "$audit_dir/boundary_current_check.py" \
     --history "$audit_dir/joint-piecewise-sources.npz" \
     --steady-only --interpolation-only --probe-grid 6 8 --probe-indices 45 90 \
     --steps .0001 --loop-half-widths .02 .1 --loop-half-widths .04 .2 \
     --loop-orders 32 64 --output /private/tmp/igrf-steady-loops.json

Use ``--steady-refinement piecewise-closed-potential-k5.json`` (with
its full path) to check the saved nested refinement. The source hash
must match. Separately, ``--steady-without-logarithms`` is a restricted
steady-space control, not an alternative model or initial condition.
Its report retains the omitted-test work defect. It improves some
near-interface derivatives but does not remove the boundary error;
do not use it to delete the logarithmic dynamic modes.

The independent electric reference now accepts these steady-preparation
reports without mislabelling them as dynamic histories. Five separate
radial/longitude refinements are saved as
``piecewise-steady-electric-k*-m*.json``. The reference still has its
own equatorial current error, recorded in
``piecewise-electric-reference-equator-control.json``; stable electric
values alone are not a current-continuity certificate. The current
driver includes those near-equatorial probes on every new run.

``piecewise-steady-independent-current-work.json`` separately tests
the prepared magnetic boundary-current operators against an independent
ideal electric gradient. That identity does not require a converged
reference current. It passes for the ten tested directions to below
9.13e-7 of the absolute boundary-work scale. Reproduce with::

   PYTHONPATH=.:src:../kompe/src VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
     python "$audit_dir/steady_electric.py" \
     --history "$audit_dir/joint-piecewise-sources.npz" \
     --boundary-checks "$audit_dir/piecewise-steady-local.json" \
     --intervals 8 --longitude-degree 20 --radial-degree 5 \
     --order 16 --longitudes 128 --work-orders 12 20 \
     --current-work-indices 0 99 199 299 324 348 349 494 495 509 \
     --output /private/tmp/igrf-independent-current-work.json

The completed same-history dynamic sequence can be repeated with a
fresh output prefix (these checks can be expensive)::

   audit_dir=docs/validation/igrf_interface_potential_audit_2026-10-14
   PYTHONPATH=.:src:../kompe/src VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
     python "$audit_dir/run_trajectory_checks.py" \
     --history "$audit_dir/joint-piecewise-energy-q8.npz" \
     --output-prefix /private/tmp/igrf-piecewise-replay

The recipe starts no solve, rejects an unresolved or changed history,
and stops on a failed command. Its outputs distinguish boundary,
current, ribbon, total-energy and individual energy-row checks. It
does not declare physical acceptance. The original eight reports use
the ``piecewise`` prefix; do not overwrite them.

Corrected-trajectory checks, 2026-10-20
--------------------------------------

``joint-conforming-energy-q8.npz`` is a completed, unregularized
3669-coordinate re-solve. The following independent reports refer
to that same history, not the preceding nonconforming history:

* ``joint-conforming-boundaries.json``: local boundary identities,
  finite-continuation ribbons and refined work.
* ``conforming-volume-currents.json``: fresh volume/sheet current
  moments, with source and harmonic controls.
* ``conforming-complete-normal-ribbons.json``: complete lower
  scalar-Green normal fields and ribbon flux.
* ``conforming-complete-current-ribbons.json``: complete sheet and
  volume toroidal ribbon contributions. The maximum closed/cap
  defects remain 1.689%/0.617%.
* ``conforming-boundary-current-sources.json`` and
  ``conforming-both-boundary-sources.json``: separate CF and scalar
  lifting source errors without altering the trajectory.
* ``conforming-paired-source-interface-control.json``: an existing
  accurate scalar/gradient table closely matches fresh interior
  source evaluation, but its independent endpoint limits are not
  conforming. No interface repair or new trajectory is certified.
* ``conforming-whole-energy-finite-volume.json``: direct volume
  energy including all represented cross terms, with magnetic
  cutoff 64/96 and radial quadrature 48/64. The total balance
  improves, but the complete lower-Green replacement and individual
  magnetic-test equations remain separate checks.

The corrected trajectory does not pass full validation. Component
interpolation of the lower CF current violates continuity; the
conforming scalar lifting is continuous but its derivatives are
not yet accurate enough. Direct source substitutions identify these
errors, but are not a consistent new solve. The full lower-Green
checks are complete in ``conforming-lower-tests-observation12.json``,
``conforming-current-tests-observation12.json`` and
``conforming-whole-energy-volume.json``. Their small energy-norm
residuals do not establish local boundary/ribbon consistency.

Reproduce the source separation with a fresh destination::

   audit_dir=docs/validation/igrf_interface_potential_audit_2026-10-14
   PYTHONPATH=.:src:../kompe/src VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
     python "$audit_dir/boundary_current_check.py" \
     --history "$audit_dir/joint-conforming-energy-q8.npz" \
     --orders 32 48 --steps 0.0002 0.0001 \
     --output /private/tmp/igrf-boundary-source-check.json

The current driver includes both direct source substitutions. The
earlier CF-only report retains the implementation hash it actually
ran. Neither changes the work matrix or magnetic reconstruction.
The original off-interface driver and its manufactured curl tests
are preserved in ``boundary-source-checks-2026-10-20.tar.gz``;
the current driver additionally tests candidate endpoint limits.

To repeat the scalar/gradient candidate control, add::

   --paired-sources "$audit_dir/closed-local-k4-paired-operators40-v128.json"

The driver checks the geometry hash and exact current/lifting
coordinate embeddings before reusing that source table. Its earlier
steady solution is not used as validation of the present trajectory.

Scalar continuity control
-------------------------

``green_probe_check.py`` separates near/distant quadrature from
whole-source, geometrically graded integration at the same physical
points. ``regional-green-source-probes.json`` records the original
scalar reconstruction (component-interpolated subtraction gradient).
Tiny jumps between the independently extrapolated scalar traces
generate artificial line-current fields. The local prediction
``-[chi]/(2*pi*d)`` accounts for the closest cap rate-field spikes
within 0.85% north and 0.96% south. These extreme near-footprint
spikes are not the complete 2.955% local Faraday error.

The optional ``--conforming-lifting`` joins scalar traces while
preserving every original source sample, then differentiates the
same interpolant. Its endpoint corrections and their limitations
are explained at the front of ``docs/source/igrf_validation.rst``.
This control does not silently change any old trajectory or matrix.
It must be carried consistently into work, moments and energy before
a new solve can be tested. Source refinement remains necessary.

Reproduce the four footprint-side probes with a fresh destination::

   audit_dir=docs/validation/igrf_interface_potential_audit_2026-10-14
   PYTHONPATH=.:src:../kompe/src VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
     python "$audit_dir/green_probe_check.py" \
     --history "$audit_dir/joint-surface-energy-q8-moments40.npz" \
     --conforming-lifting --patch-orders 8 --direct-orders 12 20 \
     --probe-indices 2 5 6 9 --output /private/tmp/igrf-conforming-probes.json

``conforming-source-tests.xml`` records 120 passing NumPy cases in
the boundary-work and spectral-energy modules. Subsequent focused
tests additionally verify that the correction leaves a smooth
degree-two spherical scalar and its derivatives unchanged.
This CPU audit is not a claim of JAX coverage or full-model acceptance.

The completed ``regional-green-conforming-probes.json`` retains
whole-source orders twelve/twenty and the original ungraded fast
quadrature. The two cap rate-field spikes shrink by factors of
approximately 102/88 after scalar conformity; direct orders
twelve/twenty agree within 0.054%/0.098%.

``regional-green-conforming-graded-probes.json`` then changes only
the fast quadrature. The neighbouring chart is subdivided according
to actual observation/footprint separation. Its discrepancy with
whole-source order twenty drops from 49.46%/49.12% to
0.00304%/0.00286% at the two cap probes, without changing the
observation grid. The two closed-side probes agree within 0.008%.
This fixes a nearly singular source integral, not an equation residual.

``conforming-source-final-tests.xml`` records 121 passing cases,
including a direct Biot--Savart check of the scalar-jump line-current
asymptote. ``graded-interface-tests.xml`` adds the independently
integrated circular-wire check of the new cross-chart quadrature
and repeats the selected-observation invariant. The full dynamics
still require consistent magnetic moments, energy and work
reassembly followed by a new solve.
``graded-harmonic-tests.xml`` additionally confirms convergence to
the known spherical-harmonic normal trace after the quadrature fix.

``conforming-interface-sources.tar.gz`` preserves the corrected
drivers, supporting scripts and tests (SHA-256
``3b8998cb680c24eda8214732c99aaa442daad911195323f63bc8586e6bdd4d31``).
The ungraded records predate the quadrature change; their run-time
hashes remain in the original JSON. The current driver reproduces
the whole-source reference and the corrected fast calculation,
not the superseded ungraded fast calculation.

Reproduce the graded fast-quadrature comparison, reusing the
whole-source reference above::

   PYTHONPATH=.:src:../kompe/src VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
     python "$audit_dir/green_probe_check.py" \
     --history "$audit_dir/joint-surface-energy-q8-moments40.npz" \
     --conforming-lifting --patch-orders 8 12 20 --direct-orders \
     --probe-indices 2 5 6 9 --output /private/tmp/igrf-graded-probes.json

Signed boundary-equation audit
-----------------------------

``joint-surface-energy-signed-weak.json`` repeats the unchanged
reference's weak check at order 96/256 longitudes and preserves the
signed normal-rate and electric-curl coefficients. No field is fitted
or replaced. ``joint-surface-energy-residual-location.json`` uses
these measured coefficients to locate the unretained degree-33--96
error and checks its Parseval norm independently.

The dynamic band error is not concentrated at the footprints as
strongly as the steady one. This does not certify the omitted tail:
at one closed probe, the finite normal rate and curl each omit about
one sixth of the direct dynamic-rate scale, largely cancelling in
their sum. See the front of ``docs/source/igrf_validation.rst`` for
the comparison and the pure-potential test identity that makes
boundary Faraday part of the magnetic weak equation.

Reproduce the localization from the stored signed evidence::

   audit_dir=docs/validation/igrf_interface_potential_audit_2026-10-14
   PYTHONPATH=.:src:../kompe/src python "$audit_dir/lower_equation.py" \
     --history "$audit_dir/joint-surface-energy-q8-moments40.npz" \
     --weak-checks "$audit_dir/joint-surface-energy-signed-weak.json" \
     --output /private/tmp/igrf-residual-location.json

``current_energy_check.py --lower-indices`` applies the existing
independent volume/Green and boundary-work checks to individual
free lower-potential tests instead of current tests. It retains the
unsymmetrized Green reciprocity difference. Upper/current magnetic
tails remain finite in these checks; they must not be described as
an independently converged complete-current energy.

``lower-tests-regional-energy-q8-q12.json`` checks five lower tests
at observation order four and source orders eight/twelve.
``lower-tests-regional-energy-observation12.json`` changes only
the observation order to twelve (source order eight). Three
regional rows improve from 9--22% disagreement with assembly to
0.1--0.5%, but one remains at 2.6%. These percentages use each
row's magnetic-rate term, not total energy. The finer maximum
error in the test-norm times rate-norm scale is 1.14e-5.
The coarse observation rule was not adequate for individual rows;
neither the assembly nor all energy directions are yet certified.
No new trajectory was solved in this diagnostic round.

``lower-tests-regional-energy-observation16.json`` continues the
same control: regional row errors are 2.789%, 0.136%, 0.449% and
0.631%, compared with the unchanged assembly. The largest successive
row change from order twelve is 0.183%. This retains the old,
nonconforming scalar interpolant, so it is not a certificate for
the proposed continuous representation.

Reproduce the finer individual check with a fresh output path::

   PYTHONPATH=.:src:../kompe/src python "$audit_dir/current_energy_check.py" \
     --history "$audit_dir/joint-surface-energy-q8-moments40.npz" \
     --lower-indices 0 1088 1284 1431 1529 \
     --degrees 96 --orders 48 --green-order 104 \
     --work-orders 32 --longitudes 256 \
     --surface-order 12 --surface-longitudes 128 --surface-near-orders 8 \
     --output /private/tmp/igrf-lower-tests-observation12.json

``boundary-equation-audit-tests.xml`` records 99 passing NumPy
cases across the spectral-energy and steady-electric tests.
``boundary-equation-jax-tests.xml`` records five repeated focused
cases: signed work, residual localization and the independent
lower/upper pure-potential energy identities. Despite the command's
JAX selection, these CPU audit tests explicitly pin NumPy, so this
record is **not JAX coverage**. These audit tests are not full
physical acceptance of the model.

``boundary-equation-final-sources.tar.gz`` preserves the final
audit drivers, supporting IGRF scripts and tests (SHA-256
``aa33541d456143c9a42ee552bfc22407ab2dc93efdb9835df03273a392d3198c``).
The result files retain their run-time source hashes. This archive
predates the scalar-continuity control above; it does not replace
the run-time provenance of newer diagnostics.

Controlled trial refinement
---------------------------

The latest comparison uses the complete toroidal reconstruction on
every trajectory. ``current_space.py`` now restricts independent
lower harmonics and bounded cap profiles as well as closed FACs.
It retains whole balanced columns and all cross terms, then starts
each reduced solve from its own steady state. No residual selects
which modes are kept. The three new histories are:

* ``joint-surface-energy-native24-p4``;
* ``joint-surface-energy-native24-p5``;
* ``joint-surface-energy-cap-p4``.

Together with the existing closed-p4 and full histories, these separate
potential, closed-current and cap-current resolution. Corrected ribbon
maxima fall from 4.80% to 1.69% for closed FAC refinement, and from
2.51% to 0.63% for cap refinement. Changing native potential degree
24/32 has little effect on ribbons.

``current_normal_check.py`` identified another diagnostic cutoff
problem: the particular-current radial magnetic field in the local
lower Faraday check. It now evaluates actual curved FACs and sheets
by direct Biot--Savart integration, without a kernel shift or source
thickness. The time-independent maps in ``current-normal-refined.npz``
are reused for all histories, not their computed residuals. Both
transverse orders 18/24 and curve-segment counts 128/256 are retained.
``current-normal-direct-cap`` and ``current-normal-direct-all`` are
the preceding controls.

With this corrected evaluation, the finest history's lower Faraday
maximum is 2.955%, rather than 3.660%. The trial comparison is still
non-monotonic in this diagnostic. Full validation remains false;
see the front table in ``docs/source/igrf_validation.rst`` for the
comparison and its scope. The older finite-current local maxima
below are historical, not certificates of converged pointwise fields.

``trial-refinement-matched-endpoints.json`` is the final comparison.
All five endpoint evaluations use source order 32. The first
``trial-refinement-summary.json`` mixed order-24 new endpoint
evaluations with order-32 predecessors; retain it as a diagnostic
control, not the comparison table. The saved flux integrals are
unchanged. ``trial_refinement_check.py`` verifies their old residuals
before combining them with the refined endpoint fields. It also
rejects different history hashes, sample times, geometry or physical
assembly matrices.

``reference-endpoints-refined.json`` independently raises source
order 32 to 48 on the full reference. The supplemental comparison
``trial-refinement-endpoint-uncertainty.json`` records maximum
relative E changes of 2.85e-9 and curl changes of 1.10e-6 in the
dynamic normal-rate norm. Sampled endpoint current continuity
improves to 2.15e-6, while lower/upper Faraday remain 2.955%/1.160%.
Endpoint quadrature therefore does not explain the remaining
boundary error. These are field differences, not differences
between scalar residual magnitudes.

The three new ``*-independent-energy.json`` records combine their
own volume integrals (orders 48/64) with their own full lower-Green
checks (observation order four/source order eight). Maximum relative
energy differences are below 2.98e-6 and normalized power defects
below 6.87e-8. There is no transfer of a predecessor's energy
certificate. As before, finite current/upper tails and operator-wide
quadrature uncertainty remain outside this test.

``trial-refinement-tests.xml`` records 271 passing CPU audit tests.
``refinement-comparison-final-tests.xml`` reruns 16 comparison/steady
tests, including three additional independent Faraday-loop sign tests
(274 distinct passing cases in the two runs). No existing tolerance
was weakened.

``trial-refinement-final-sources.tar.gz`` preserves the final audit
drivers, supporting IGRF scripts and tests (SHA-256
``eb0d18e23b07f57fd53ff8a2be72deab43e6544ce0a818977c72ab5b728d92ca``).
Individual reports retain their original implementation provenance;
the archive does not retroactively assign later code to earlier runs.

Reproduce a coordinated control with fresh output paths::

   audit_dir=docs/validation/igrf_interface_potential_audit_2026-10-14
   PYTHONPATH=.:src:../kompe/src VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
     python "$audit_dir/current_space.py" \
     --history "$audit_dir/joint-surface-energy-q8-moments40.npz" \
     --degree 4 --native-degree 24 --output /private/tmp/igrf-native24-p4.json

For a cap-only restriction use ``--degree 5 --cap-degree 4`` and omit
``--native-degree``. The ambient physical coordinates stay unchanged
for independent current, boundary and energy checks. This is a
resolution experiment, not a proposal to remove these modes from the
model.

To rebuild the final comparison after its listed diagnostic runs::

   PYTHONPATH=.:src:../kompe/src VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
     python "$audit_dir/trial_refinement_check.py" \
     --normal-fields "$audit_dir/current-normal-refined.npz" \
     --output /private/tmp/igrf-matched-refinement.json

Add ``--endpoint-refinement "$audit_dir/reference-endpoints-refined.json"``
to include the independent finer endpoint control.

Current-test energy and complete toroidal ribbons
-------------------------------------------------

The individual weak-current checks are now complete on the selected
``99a08893...`` trajectory, for 16 closed coordinates, 13 cap/sheet
coordinates, and four energy-minimizing current/potential combinations.
They are not all 523 current tests or an operator-wide error bound.
Reports:

* ``current-tests-closed-p5.json``;
* ``current-tests-cap-sheet-near8.json``;
* ``current-tests-minimum-energy-near8.json``.

The independent magnetic pairings agree with the assembly within
3.04e-14, 4.37e-6 and 1.03e-6 in the respective assembled
test-field/rate norm scales. They retain the lower ball, full lower
scalar jump and cross terms. Boundary test work retains Hall and
the drive. No energy modification is justified by these checks.

The large ribbon discrepancy has a demonstrable reconstruction
component. ``ribbon-current-upper-cutoffs.json`` and
``ribbon-poloidal-toroidal-cutoffs.json`` isolate the oscillation in
the toroidal current field, not the regular upper potential.
At the worst closed probe the original complete-lower residual
swings from 2.88% to 7.18% over cutoffs 48--96.

``ribbon_components.py`` now integrates the complete spherical
surface-Laplacian inverse of the transported radial current,
including sheets and volume FACs. This determines the toroidal
magnetic field without an angular cutoff. It is a mathematical
current inverse, **not radial conducting field lines or additional
physical current sheets**. No smoothing or residual fit is applied.
The same stored ODE rates and boundary E are used throughout.

``ribbon-complete-toroidal-sheet.json`` restores the sheet part alone;
the closed maximum becomes 3.08%.
``ribbon-complete-toroidal-q12-q18.json`` restores both contributions;
the closed/cap maxima become about 1.69%/0.63%.
Some originally smaller residuals increase. These are not alternate
trajectories, nor a repair of radial-boundary Faraday errors.
The final source-order-24 control is
``ribbon-complete-toroidal-q24.json``; its maxima are 1.69364%
closed and 0.62603% cap. Source orders 18/24 change the reconstructed
electric vector by at most 5.36e-6 of the local electric scale.
``ribbon-complete-toroidal-q18-r48.json`` checks ribbon orders 48/72
at fixed source order 18; their vector difference is below 9.20e-7
in that scale. Neither estimate is obtained by subtracting scalar
residual magnitudes.
The complete kernel and the oscillatory finite-kernel check need
separate quadrature resolution: the saved finite-source partial
sums are not certified merely because the full Green field converges.

Tests independently verify the finite-kernel addition theorem,
the exact field of a latitude-current ring, and the volume current
``j=B_dipole`` with ``B_phi=sin(theta)/r**2``. The energy checker
reuses the same contracted volume and lower-Green integrations for
whole-state and individual-test pairings instead of maintaining
two formulas.
``current-ribbon-final-tests.xml`` records 223 passing NumPy/fallback
audit tests, with no warning suppression or changed tolerances in
existing tests. These are not a rerun of the production JAX suite.
``current-ribbon-final-sources.tar.gz`` preserves the final checked
drivers, supporting numerical code and tests (SHA-256
``f2ff682a8869538431eb7c2abe565000a7fc88eb870dce67197ab52259bbf968``).
Earlier reports retain their own provenance; this bundle is the
final reproducible implementation, not a claim that intermediate
reports were produced after later formatting changes.

To reproduce with a fresh output path::

   audit_dir=docs/validation/igrf_interface_potential_audit_2026-10-14
   PYTHONPATH=.:src:../kompe/src VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
     python "$audit_dir/ribbon_components.py" \
     --history "$audit_dir/joint-surface-energy-q8-moments40.npz" \
     --complete-ribbons "$audit_dir/joint-surface-energy-q8-moments40-complete-ribbons.json" \
     --degrees 96 --complete-sheet-toroidal --volume-source-orders 12 18 \
     --output /private/tmp/igrf-complete-toroidal-new.json

All checks remain experimental. The corrected reconstruction must
be used for subsequent trial-space refinements; the old cutoff
oscillations cannot establish or disprove physical convergence.

Latest lower-Green trajectory: experimental, not accepted
---------------------------------------------------------

``joint-surface-energy-q8-moments40`` is an actual re-solve with the
complete lower scalar-jump Green energy. Its history hash is
``99a08893e4101c63436080e2404e5dae8d164c6ea1b9520f20535423f5efe0e7``.
It retains the same 3669 coordinates, including all 523 FAC/sheet
coordinates. There is no degree increase, filtering, eigenvalue repair
or changed boundary law. Current-tied lower liftings and their cross
terms are included, not just the free-potential block.

``surface_energy.py`` separates exact native harmonic terms and uses
direct Duffy source patches for the remaining weakly singular Green
integral. The observation-order-four matrix was indefinite and was
not evolved. Order eight is positive; its reciprocity defect is 0.813%,
down from 11.7%. The known weak direction's energy changes from
4.29676e-7 in the preceding cutoff-96 representation to 7.06135e-6,
within 0.647% of the independent surface estimate 7.01597e-6.
The full matrix has not acquired a quadrature-error certificate merely
because it is now positive.

The first ``q8-v128-near8`` candidate underintegrated the smooth
harmonic cross moments. ``surface_moments.py`` recomputes those
ordinary integrals independently of the singular remainder. Orders
32 and 40 give re-solved histories agreeing within 2.62e-13 in the
boundary-work norm. No residual is fitted or field deleted. Use
``--moment-order 40`` in a fresh full assembly.

Diagnostics named ``joint-surface-energy-q8-*`` without ``moments40``
refer to the superseded candidate, not the corrected history.
Boundary, current and energy checks must all identify the latter.

The completed, matching evidence is indexed by
``joint-surface-energy-q8-moments40-validation.json``. It records:

* Current-moment defects through degree 96 of 5.248e-5 for states and
  9.525e-5 for rates, including the separating sheets.
* Lower/upper weak Faraday defects of 0.9070%/0.8226%. Independent
  boundary quadrature changes are much smaller than these defects.
* Local lower/upper Faraday defects of 3.660%/1.160%. The lower check
  includes the complete scalar potential and its current-tied lifting.
* Relative independent energy discrepancy of 3.031e-6, with normalized
  power-balance defect at most 6.943e-8.

The energy check recomputes the finite-volume contribution on this
trajectory and replaces its truncated lower-potential energy by the
surface Green form. All potential/current cross terms are retained.
Volume orders 48/64 agree to roundoff; source orders 8/12 change total
energy by at most 5.74e-8 relative. Smooth harmonic moments reuse the
separately converged orders 32/40. This checks the hybrid energy
representation, not the omitted upper/current tails or every direction
of its singular Gram matrix.

The initial closed/cap ribbon defects are 7.151%/2.167% with the finite
degree-96 continuation. The complete-lower field check below leaves
them essentially unchanged. They are not a full-volume validation of
the new energy representation. The remaining steady boundary defect also
cannot be repaired by changing the energy matrix alone: the steady
equation is ``D x + f = 0``, independent of ``H``.

``surface-green-patch-tests.xml`` and ``surface-green-moment-tests.xml``
cover 201 distinct passing implementation cases; the latter reruns all
70 spectral-energy cases. These tests do not override the failed
physical acceptance checks.

The regional-only control is deliberately NOT adopted. Removing the
independent native harmonics yields a positive energy matrix, but a
lower steady curl probe grows from 0.594% to 334% of the local E/r
scale. Stable contracted evaluation confirms it. See
``regional-only-steady-control`` and
``stable-potential-evaluation-control``.

Reproduce the full lower-energy assembly using a fresh destination::

   audit_dir=docs/validation/igrf_interface_potential_audit_2026-10-14
   PYTHONPATH=.:src:../kompe/src VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
     python "$audit_dir/surface_energy.py" \
     --history "$audit_dir/joint-native32-energy96-radial40-continuity.npz" \
     --order 8 --longitudes 128 --near-order 8 --moment-order 40 --solve \
     --output /private/tmp/igrf-surface-energy.json

Reuse the already integrated singular remainder to refine only its
smooth cross terms::

   PYTHONPATH=.:src:../kompe/src VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
     python "$audit_dir/surface_moments.py" \
     --history "$audit_dir/joint-surface-energy-q8-v128-near8.npz" \
     --order 40 --longitudes 128 --output /private/tmp/igrf-surface-moments40.json

Independent steady reference and dynamic control
-------------------------------------------------

``joint-surface-energy-q8-moments40-steady-tests.json`` independently
reintegrates every retained free-potential equation. Their relative
dual work residuals are below 3.19e-9 lower and 1.16e-11 upper.
This excludes an inaccurate linear solve or substantial error in
those retained steady equations; the FAC rows were not re-integrated
by this particular check.

``steady_electric.py`` solves the independent stationary problem:
one electrostatic potential per connected tube, the same inverted
boundary loads, and weak current continuity. A common potential value
at the separating junction leaves its transverse derivatives free.
There is no magnetic energy matrix or FAC source expansion in this
reference. Independent endpoint-current and junction-flux checks
test the resulting solution, rather than counting its imposed
gradient/ideality properties as verification.

``steady-electric-p5-k8-m28-q16.json`` uses quintic splines on eight
radial intervals and apex-longitude order 28. Its E differs from the
magnetic steady solution by at most 0.1244% at the recorded probes.
The largest endpoint-current mismatch is 4.46e-4 relative to the
sum of endpoint current/radius scales. At chart distance 0.005,
the sampled junction-flux defects are 4.39e-5 and 5.85e-6.
Longitude and radial refinements are retained in the neighbouring
``steady-electric-*`` records. These finite samples do not certify
singular limits or establish the dynamic model.

``trace_projection_check.py --ribbon-source-orders`` now replaces the
truncated lower free-space field by its complete double-layer field
in each ribbon. It includes current-tied liftings, uses source-centred
patches with analytic Taylor subtraction, and preserves the same ODE
rates, current and upper fields. There is no shifted source or fitted
correction. The matching ``-complete-ribbons.json`` result gives
7.1755% closed and 2.16693% cap defects. Source orders 8/12 and ribbon
orders 48/72 agree well: the omitted lower tail was a diagnostic
omission, but does not explain the main dynamic discrepancy.

``current_space.py`` now uses the current complete-energy history,
not the obsolete raw-coordinate convention preserved in
``energy-longitude-sources.tar.gz``. It retains all potentials, caps
and sheets while changing only the additional closed-FAC radial
degree. The degree-four control ``joint-surface-energy-closed-p4``
has history hash
``51692175e975b386d8db00a686c7fbe54345c39bcf6ca756dcbe67246fd01784``.
Re-solving degree four to five reduces the largest closed ribbon
defect from 9.8245% to 7.1510%, while the cap error stays near 2.17%.
But the worst lower steady curl increases from 0.1833% to 0.5974%
of the local E/r scale. There is no uniform convergence demonstration,
and the smaller current space is not adopted as a replacement.
Fresh current checks on both histories remain below 1.168e-4 across
all tested moment bands for both states and rates.

``joint-surface-energy-closed-p4-independent-energy.json`` records the
control's own volume-plus-lower-Green energy, not an inherited budget.
Volume orders 48/64, source orders 8/12 and boundary-work orders 32/48
give a maximum relative energy difference of 3.029e-6 and normalized
power defect of 6.923e-8. Source refinement changes energy by 5.732e-8;
volume refinement changes it by less than 3e-15. The same upper/current
tail and operator-wide limitations apply as for the degree-five
history. A small total-energy discrepancy does not bound the error
in each current-test equation.

``closure-and-energy-tests.xml`` records 157 passing cases in the final
three-file run. They include manufactured solid-harmonic fields,
inverse-load signs, junction fluxes, a re-solved diagonal ODE and
same-trajectory energy composition through the command-line tool.
The near-sheet manufactured test
compares source orders 12/24 and requires convergence as well as the
absolute error bound. These are CPU validation-tool tests, not a new
claim about production NumPy/JAX simulation coverage.

``steady-reference-ribbon-run-sources.tar.gz`` preserves the audit
sources before final formatting and report-metadata cleanup
(SHA-256 ``fac9df97b3a2587cb47d6e912b0253e1cc22c61e17ebedbbf3f98884c34a4c9d``).
The earlier volume-checker source is already preserved in
``mixed-radial-energy-sources.tar.gz``. The current driver now carries
only its parent's physical assembly metadata, not old diagnostic
values or elapsed time. Completed older evidence is left unchanged.

To reproduce with fresh output paths::

   audit_dir=docs/validation/igrf_interface_potential_audit_2026-10-14
   PYTHONPATH=.:src:../kompe/src VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
     python "$audit_dir/steady_electric.py" \
     --history "$audit_dir/joint-surface-energy-q8-moments40.npz" \
     --boundary-checks "$audit_dir/joint-surface-energy-q8-moments40-boundaries.json" \
     --radial-degree 5 --intervals 8 --longitude-degree 28 --order 16 --longitudes 160 \
     --output /private/tmp/igrf-steady-reference.json
   PYTHONPATH=.:src:../kompe/src VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
     python "$audit_dir/current_space.py" \
     --history "$audit_dir/joint-surface-energy-q8-moments40.npz" --degree 4 \
     --output /private/tmp/igrf-closed-degree4.json

The energy checker can now combine independent volume and lower Green
integrals directly. It checks matching history hashes and sample times,
retains every integration-rule combination, and subtracts the finite
lower harmonic contribution exactly once::

   PYTHONPATH=.:src:../kompe/src VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
     python "$audit_dir/trace_energy_check.py" \
     --history "$audit_dir/joint-surface-energy-closed-p4.npz" \
     --degrees 96 --orders 48 64 --green-order 104 \
     --boundary-checks "$audit_dir/joint-surface-energy-closed-p4-boundaries.json" \
     --lower-energy-checks \
       "$audit_dir/joint-surface-energy-closed-p4-energy-q4-near8.json" \
       "$audit_dir/joint-surface-energy-closed-p4-energy-q4-near12.json" \
     --output /private/tmp/igrf-closed-degree4-independent-energy.json

Preceding corrected-current trajectory: not accepted
-----------------------------------------------------

Start with ``joint-energy96-radial40-validation.json``. It checks that
current, boundary and independent energy evidence identify the same
saved trajectory and sample times, and retains each report's hash.
The history SHA-256 is
``e0bf001fd37b645d5b30bf0d694aa121630750cb79de57829631da495ded9ee7``.

``joint-energy-band81-96-radial40`` replaces the earlier band with
fresh source integration and 40 radial nodes. The re-solve
``joint-native32-energy96-radial40-continuity`` retains the complete
physical trial and all currents. The maximum degree-1--96 weak-current
defects decrease from 5.89/11.73 to 5.25e-5/9.53e-5 for states/rates.
These are ratios over the tested radii, not pointwise or uniform bounds.
No smoothing, mode deletion, eigenvalue shift or new physics is used.
Preparation and radial resolution both changed; this is not an
isolated radial-order convergence study.

The same trajectory's full volume energy agrees with its Gram form
to 7.5e-15 relative. Independently integrated boundary work closes
the budget within 3.18e-14. Its lower/upper local Faraday defects are
still 9.33%/1.16%, and its closed/cap ribbon defects are 7.17%/2.17%.
The model has therefore NOT passed full validation. These nonzero
induction defects must not be described as fixed by the current repair.

The ``-independent-energy`` report pairs the saved ``-energy`` volume
results with ``-boundaries`` using
``trace_energy_check.independent_energy_balances``; it does not silently
recompute or change the trajectory. The full current test is
``joint-energy96-radial40-currents.json``. There is no matching validated
trajectory for the newer refined steady spaces.

``joint-energy96-radial40-potential-counterexample.json`` tests the
identical earlier pure-potential direction against the NEW energy
matrix, after checking every spatial-trial array and its direction
hash. Retained quadratic energy is 4.29676e-7; the independently
estimated lower-sheet form is 7.01597e-6, or 16.33 times larger.
The upper scalar trace and currents vanish for this vector, so an
omitted current cross term cannot cancel the discrepancy. This is not
the trajectory's total energy error or a substituted correction.
Source quadrature uncertainty remains documented. It identifies a
separate unresolved energy representation after the current repair.

To reproduce the corrected band and re-solve with fresh outputs::

   audit_dir=docs/validation/igrf_interface_potential_audit_2026-10-14
   PYTHONPATH=.:src:../kompe/src VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
     python "$audit_dir/trace_energy_band.py" \
     --history "$audit_dir/joint-native32-energy80-continuity.npz" \
     --degrees 81 96 --radial-order 40 --source-order 96 --longitudes 224 \
     --projection-order 48 --upper-projection-order 96 \
     --energy-order 88 --green-order 88 --output /private/tmp/igrf-band40.json
   PYTHONPATH=.:src:../kompe/src VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
     python "$audit_dir/refine_energy.py" \
     --history "$audit_dir/joint-native32-energy80-continuity.npz" \
     --bands /private/tmp/igrf-band40.json --output /private/tmp/igrf-current-repair.json

``mixed-radial-energy-sources.tar.gz`` preserves the final audit sources
(SHA-256 ``e2e6ca1b132d9f70c05795b0d8ee2b0ddcbc4c3a612964542aad20897da5ec33``).
The preceding ``complete-energy-sources.tar.gz`` preserves the code
before unequal radial orders were supported
(``3ff2c64bd33d3989666b3a879217d5f2a8caf0fe60ba3fb9eab3654543af23b2``).
Neither archive is a physical acceptance certificate.

Rejected cutoff-only re-solve
------------------------------

``joint-native32-energy96-continuity`` re-solves the original
3669-coordinate trial with the next complete magnetic energy band.
All 523 FAC/sheet coordinates and boundary work are unchanged.
``refine_energy.py`` now accepts an already-refined history and applies
its continuity-Hermite current correction to each NEW band only.
This is not the missing energy solve for the newer 5709-coordinate
steady mesh.

The matching ``joint-energy96-continuity-boundaries`` report gives a
maximum lower Faraday probe of 9.33%, versus 23.26% at cutoff 80.
Several individual probes worsen. Closed and cap ribbon maxima grow
from 5.789%/1.740% to 7.168%/2.166%. These measures use different
normalizations, explicitly recorded in the reports. Do not read them
as total-field errors. There is no uniform convergence demonstration.

``joint-energy96-continuity-currents`` also rejects the added band's
radial-current reconstruction. At gap fraction 0.99999 its complete
weak-current defects are 5.89 for states and 11.73 for rates, dominated
by the CF current obtained from the radial derivative. The same report's
1--80 moments remain below 5.87e-5 and 1.16e-4. Fresh source orders 64
and 96 differ by at most 3.22e-10 across the tested radii. This
distinguishes the measured reconstruction error from quadrature error
in the diagnostic, but does not yet separate old source-preparation
error from insufficient radial interpolation. The cutoff-96 trajectory
must not be presented as a validated improvement.

``joint-energy96-original-source-nodes.json`` compares original nodes
0, 16 and 31, where radial interpolation reproduces its stored data.
The near-upper node disagrees with fresh source integrals by 0.148%
for states and 0.398% for rates; interior discrepancies are below
5.9e-7. The fresh rules agree within 7.06e-10. Thus the old band's
source preparation contributes a demonstrated error, although the
much larger between-node derivative error is not fully attributed
by this test. ``radial_source_check.py`` preserves this separation
without changing the history or fitting a residual.

``joint-energy96-continuity-weak`` independently integrates global
Faraday moments. The full retained norms are 1.742% lower and 0.8225%
upper. Work orders 96 to 112 change the residual vectors by only
3.23e-12 and 2.74e-9 of the normal-rate norms. The lower residual is
mostly transient; the upper one contains substantial steady error.

Different radial orders are now allowed in separate current bands.
Continuity-Hermite interpolation is applied BEFORE zero-padding,
at each band's original source nodes. This does not resample currents
or invent derivative observations. ``mixed-radial-band-tests.xml``
records ten focused passing cases, including unequal radial orders,
incremental energy assembly and independent budget identity checks.
The full updated spectral-energy file records 65 passes in
``mixed-radial-energy-final-tests.xml``. ``complete-green-current-tests.xml`` records
190 current/source/interface checks and the nonspectral part of
``complete-green-energy-tests.xml`` contributes 110 cases. Altogether
365 current cases are covered across these runs, not one 365-case run.

``joint-energy96-continuity-independent-energy`` combines direct volume
integration with independently reintegrated boundary work on this SAME
history. At radial order 64 the relative energy agreement is 1.62e-11
and the normalized power-balance defect stays below 4.74e-13 over both
boundary rules. The quadrature still uses the prepared source tables.
This verifies finite energy accounting, not continuum Faraday or the
unrepresented potential tail.

Reproduce the incremental solve and independent budget with fresh output
paths (the first command uses the already prepared complete band)::

   audit_dir=docs/validation/igrf_interface_potential_audit_2026-10-14
   PYTHONPATH=.:src:../kompe/src VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
     python "$audit_dir/refine_energy.py" \
     --history "$audit_dir/joint-native32-energy80-continuity.npz" \
     --bands "$audit_dir/joint-energy-band81-96.json" \
     --output /private/tmp/igrf-energy96.json

   PYTHONPATH=.:src:../kompe/src VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
     python "$audit_dir/trace_energy_check.py" \
     --history "$audit_dir/joint-native32-energy96-continuity.npz" \
     --degrees 96 --orders 48 64 --green-order 72 \
     --boundary-checks "$audit_dir/joint-energy96-continuity-boundaries.json" \
     --output /private/tmp/igrf-independent-energy.json

The budget refuses mismatched trajectory hashes or time axes. The
volume and boundary reports retain their own source hashes. Older
source hashes inherited by the re-solve describe its prepared inputs,
not newly executed code.

Latest energy result, 2026-10-20
--------------------------------

The complete finite-gap Green assembly is implemented and independently
tested. The new trajectory at the top uses its source-integrated lower
Gram; the preceding cutoff-96 control still uses harmonic energy.
``trace_energy.magnetic_energy`` can combine an all-space
lower-jump Gram with the upper reflection, particular-current energy,
and every potential/current cross term. The supplied Gram must include
current-tied lower liftings; a free-potential-only block is insufficient.
``current_amplitudes`` permits mixed fields and current coordinates
that are not the final columns. No physical modes are removed.

``joint-energy80-trajectory-mass-action-refined.json`` tests the
unresolved direction on the actual reference states and ODE rates.
It reuses the stored independent normal field through reciprocity.
Direct mixed pairings change sign or magnitude under refinement, even
though that direction's self-energy is much better converged.
Subtracting a known harmonic field before the singular pairing, and
integrating its smooth contribution separately, is an exact identity.
This makes the mixed result substantially more stable without changing
the state, test function, energy matrix or boundary equations.

At times 1, 5, 20 and 60, the final free-rate pairings are respectively
-1.05793e-13, -7.99295e-14, 2.09101e-14 and 3.58961e-15 in the audit's
normalization. Observation orders 8 versus 16 change them by 1.38%,
1.35%, 0.293% and 0.343%. Smooth integration orders 32 versus 40 differ
by at most 1.10e-7 relative. The older 128-longitude source-panel control
differs from the newer order-8/64 control by 0.18--0.35%; it changes
both panels and longitudes, so it is not an isolated convergence test.
All source actions still use order 8. Source-order refinement of these
mixed pairings is outstanding.

Compared with the saved mass action, replacing only this free-potential
pairing would alter that small equation row by factors 758, 144, 55.6
and 43.0. These are NOT relative total-field or total-energy errors.
Other omitted terms could cancel part of the discrepancy. This narrows
the dynamic investigation but does not validate a trajectory or justify
a rank-one mass correction. No such correction was made.

Reproduce the mixed-action control without repeating the expensive
source integrations::

   audit_dir=docs/validation/igrf_interface_potential_audit_2026-10-14
   PYTHONPATH=.:src:../kompe/src VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
     python "$audit_dir/energy_action_check.py" \
     --history "$audit_dir/joint-native32-energy80-continuity.npz" \
     --observations "$audit_dir/joint-energy80-neighbour-panels-o8-v64.json" \
                    "$audit_dir/joint-energy80-neighbour-panels-o16-v64.json" \
                    "$audit_dir/joint-energy80-duffy-global-o8-v128.json" \
     --projection-orders 32 40 \
     --output /private/tmp/igrf-mass-action.json

``complete-green-energy-tests.xml`` records 166 passes, including
independent full volume/Green comparisons. ``energy-action-identity-tests.xml``
adds two gauge and harmonic-subtraction checks. The source-integrated
complete Gram agrees with direct volume integration to 3.2740e-8
relative. These are implementation checks, not full IGRF acceptance.

Current nested potential study
------------------------------

The ``closed-local-k8-m28/32-complete-work`` and
``closed-local-k12-m32-complete-work`` reports extend the original
``closed-local-k8-paired40-v128-complete-work`` steady solve. They refine
potential longitude degree from 24 to 28 and 32, then the closed knots
from eight to twelve, keeping all 523 currents and physical laws.
None has a matching full energy or trajectory.
The zero/four/eight-knot ring reports are ``closed-local-k0/4/8`` with
suffix ``-common-work-observables``; the final eight-knot report is
``closed-local-k8-complete-work-checks``. Their NPZ files retain E,
sheet current and curl on identical rings, with report hashes.
``--compare-to`` checks input/probe identity before measuring changes.

At closed angle 1.3 the two ring curl percentages decrease from
0.64077/0.83423 to 0.14938/0.13875 to 0.11766/0.07122. These measure
radius times curl divided by E, not relative E error. The successive
maximum ring E changes are about 0.00522% and 0.000865%. Remaining
mode-25 power on leg 0 motivated the longitude refinement. At degrees
28 and 32 the ring percentages are 0.06820/0.06207 and 0.06587/0.05913;
twelve knots then give 0.04503/0.03517. The corresponding ``-checks``
reports retain fields and independent work reintegration. Pointwise
probes do not all improve; these are not uniform error bounds.
Endpoint mapping remains about 0.04--0.14%; energy and dynamics are
still unvalidated for this space. See the main note for qualifications.

``source_work_refinement.py --closed-knots`` now specifies the
independent potential mesh without re-preparing current operators.
An empty knot list gives the original space; omission uses the source
preparation control's four knots. Knots are in normalized endpoint
dipole latitude, not physical transition widths. Reproduce the latest
eight-knot, degree-32 solve with a fresh output path::

   audit_dir=docs/validation/igrf_interface_potential_audit_2026-10-14
   PYTHONPATH=.:src:../kompe/src VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
     python "$audit_dir/source_work_refinement.py" \
     --sources "$audit_dir/closed-local-k4-paired-operators40-v128.json" \
     --closed-knots .875 .9375 .96875 .984375 .8125 .90625 .953125 .9765625 \
     --lower-longitude-degree 32 \
     --work-order 20 --longitudes 192 --probe-order 40 \
     --output /private/tmp/igrf-complete-work.json

All lower work blocks now use one common rule. Old lower current work
is separated on its original rule, preserving only the upper work;
subtracting it on the refined rule would retain its old quadrature
error. The saved ``lower_current_work`` and ``upper_current_work``
make this ownership explicit. The fixed-eight-knot ``-common-work``
control isolates this final correction; its effects are tiny and do
not explain the remaining plateau. ``lower_source_work`` now returns
complete lower blocks, not a mixture of blocks and differences.

The active assembly evaluates the actual trial gradients before
quadratic integration. The old congruence of a rounded raw Gram matrix
amplified cancellation in overlap coordinates. Identical-rule and finer
work reintegration left the same approximately 1.7e-8 discrepancy at
degree 32; the physical scalar/gradient evaluator now defines both
assembly and diagnostics directly. Reports with ``-complete-work``
precede this change; ``-direct-work`` records new re-solves. This is a
floating-point repair, not a filter, fixed-FAC solve or new boundary law.
``steady_source_check.py`` also reads the saved longitude degree, rather
than silently evaluating a refined state in the old degree-24 space.

The completed direct-work solves give angle-1.3 ring percentages
0.06563/0.05914 at eight knots and 0.04432/0.03477 at twelve knots.
The eight-knot independently integrated work discrepancy falls from
1.69e-8 to 1.27e-9. This repairs assembly cancellation but does not
eliminate pointwise curl or endpoint mapping error. The matched
``-direct-work-checks`` reports preserve the comparison fields.
The decisive identical-rule control is
``closed-local-k8-m32-direct-same-rule.json``: work discrepancy falls
from 1.68e-8 to 1.09e-13 without changing trial, equations or quadrature.
The roughly 1.3e-9 finer-rule discrepancy is separate integration error.

The shared potential evaluator flattens point/component axes for a
dense coordinate transform, then restores them. A representative
256-by-3-by-1470 batch took 14.76 s as batched tiny products versus
0.078 s as one matrix product, with identical values in that check.
This is a microbenchmark, not an end-to-end claim. Old prepared vector
tables are released after their work has been separated; the scalar
source interpolant alone is needed for the new assembly.

The scalar evaluator contracts each distinct transverse angle once
before evaluating its Fourier ring. On a representative 256-point,
872-source batch, this reduced 0.519 s to 0.029 s, agreeing with the
former values/derivatives within 8e-16 relative. This is a microbenchmark,
not an end-to-end speed guarantee. Manufactured tests cover shuffled
points, independent derivatives, polar factors and scientific axes.

The active work driver no longer contains the old fixed-FAC-only solve
branch or loads its saved amplitudes. ``closed-local-k8-coupled-only-replay``
repeats the complete-work solve after that deletion: every saved matrix,
state coefficient, direct boundary check and scalar interface check is
bit-for-bit identical. It is a cleanup replay, not new convergence evidence.

Energy integration and reproducibility
--------------------------------------

The independent energy experiment still uses the older named history
``joint-native32-energy80-continuity.npz``, not the refined steady states.
``potential_energy_quadrature.py`` evaluates the actual scalar potential
with source-centred panels. It compares positive pair-difference energy
with the normal-field pairing, without changing a model energy matrix.

Completed observation integrals retain hashed ``.observations8.npz``
samples: points, chart labels, area weights, scalar, normal field and
positive density. ``observation_energy(samples)`` recombines those values
in a stable scalar gauge. No magnetic-flux defect is projected away.
Exact panel reuse across observation legs reduces repeated work; no
interpolation, softened singularity or rounded cache key is involved.

The completed ``joint-energy80-duffy-global-o8-v128.json`` contains
16,384 observations and gives free-space Gram energy 7.020510674e-6.
The normal pairing gives 7.060765265e-6: 0.573% disagreement remains.
``joint-energy80-observation-recombination.json`` checks every phase
of 32- and 64-longitude subsamples of the stored actions. The 32-point
totals range from 6.5600e-6 to 7.4806e-6; each 64-point total is within
0.0029% of the 128-point total. The earlier longitude aliasing is clear,
but this does not settle transverse or source quadrature, full matrix
accuracy, cross terms or dynamics.

Reproduce the full-sphere diagnostic with a fresh destination::

   audit_dir=docs/validation/igrf_interface_potential_audit_2026-10-14
   PYTHONPATH=.:src:../kompe/src VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
     python "$audit_dir/potential_energy_quadrature.py" \
     --history "$audit_dir/joint-native32-energy80-continuity.npz" \
     --source-orders 8 --observation-grid 16 64 \
     --output /private/tmp/igrf-observation-energy.json

The norm controls ``observation-norms-v128/256.json`` isolate ordinary
observation quadrature from singular source integration.
``observation-taylor-o8-v512.json`` is a comparison with the earlier
product rule, not an accepted energy correction. Source order,
observation order and magnetic harmonic cutoff are different controls.

Source localization now identifies a missing near-interface subdivision:
the opposite chart's kernel is nearly singular although it contains no
coincident source. The active source rule grades that endpoint panel by
the actual observation/footprint separation, retaining all spline knots
and physical fields. It adds no model coordinates or transition width.
The earlier four probes missed the main positive-density contributions.

``energy-neighbour-gradient-probes.json`` uses explicit high-contribution
and near-footprint probes with the independent gradient Green identity.
Use ``--probe REGION ANGLE LONGITUDE LEG`` to reproduce other points;
angles are chart radians, not geographic latitude. ``--normal-form``
selects scalar or gradient evaluation, never a silent fallback. Scalar
normal evaluation loses precision at extremely close points when a
large common gauge is subtracted; the gradient identity avoids this.
The two identities share the same source panels and physical potential.

The evaluator reuses the quadrature's surface Jacobian, omits large
unused derivative arrays for scalar-only work, and combines overlapping
harmonic coefficients before synthesis. The diagnostic loads only the
needed trace data, not the history's full work and energy matrices.
``energy-neighbour-contracted-probes.json`` checks the final evaluator.
The whole-sphere neighbouring-panel control is
``joint-energy80-neighbour-panels-o8-v64.json``. All 8,192 observations
completed. On the matching phase-0/64-longitude observation grid, the
positive integral changes from 7.020712650e-6 to 7.017409851e-6 and the
normal-field pairing from 7.060795770e-6 to 7.053162747e-6. Their relative
discrepancy decreases from 0.57093% to 0.50949%: the local fix does not
explain most of the global mismatch. The normalized flux defect worsens
from 1.09e-5 to 1.59e-5. This motivates the observation refinement
below; these source-rule controls are not a new energy matrix or
dynamic trajectory. The saved samples have SHA-256
``76e1879a6a7068f36351d5e2c364336822f00200ba109b7d6142d89efc4c513c``.
The run retains its actual launch-source hashes; the later contracted
probe and steady replay check the final, algebraically cleaned evaluator.

At the high-contribution cap probe (angle 0.0450235763, longitude
0.6381360078, leg 1), the corrected gradient normal fields at orders
16 and 24 agree to 1.21e-7 relative; positive densities agree to 6.52e-7.
At the much closer probe (angle 0.0001080748, longitude 0, leg 1), the
normal difference is still 7.45e-5, while density agrees to 2.83e-7.
These are point-specific source-order changes, not whole-operator bounds.
The final contracted evaluation replay preserves the twelve-knot
steady E and sheet-current rings to 1.10e-14 relative in
``closed-local-k12-m32-contracted-replay.json``.

``neighbour-panels-acceptance-tests.xml`` records 195 focused passes;
``energy-neighbour-sources.tar.gz`` snapshots that audit's sources.
Exploratory localization, the first per-leg panel rule, scratch drivers
and intermediate test logs are retained in the verified
``energy-neighbour-development.tar.gz`` rather than mixed into the
active reports. Its intermediate failed test log is not an acceptance
record. No earlier evidence or physical model coordinate was deleted.
The rejected fixed-product-grid comparison branch has been removed
from the active energy driver. Its code remains reproducible from
``nested-direct-work-sources.tar.gz``; its earlier results are retained.

``nested-direct-work-sources.tar.gz`` preserves the source snapshot for
the direct-work re-solves. ``nested-longitude-tests.xml`` records the
188-test nested-refinement check; ``direct-work-final-tests.xml``
records 189 passes including work-cancellation and large-gauge cases.
These are focused CPU audit tests, not the full NumPy/JAX simulation
suite. Ruff and strict Sphinx checks are separate software checks.

Completed whole-sphere observation refinement
----------------------------------------------

``joint-energy80-neighbour-panels-o16-v64.json`` completed all 16,384
observations. It retains source order 8, 64 longitudes and the same
history/direction hashes. Positive energy is 7.015969485e-6; the normal
pairing is 7.016081823e-6. Their difference falls from 0.50949% at
observation order 8 to 0.001601% at order 16, a factor of 318. The
normalized flux defect falls from 1.59e-5 to 2.11e-6. The positive
integral itself changes by -0.02053%, so the small two-form difference
is not an absolute error bound. Source accuracy and other matrix
directions still require independent control.

The sample hash is
``243de48d40f45e2408569906eb1d931bac214ff44c1daa981abe8b64dfe7e2a5``.
The low-level source rule is unchanged. The algebraic evaluator cleanup
lies between the runs; the four common probes differ by at most 6.63e-8
relative in normal field and 1.55e-10 in density. Launch sources for
the finer run are retained in ``energy-neighbour-sources.tar.gz``.
This is one fixed-vector energy control, not a new model matrix or a
dynamic re-solve. Its energy remains 32.88 times the old retained value.

Directional source refinement
-------------------------------

``energy-normal-pairing-probes.json`` retains twelve points selected
from the actual energy and flux integrands, with gradient normal-field
evaluation at source orders 8, 16 and 24. The companion
``energy-normal-pairing-longitude24.json`` holds the far-panel longitude
order at 24 while varying transverse order. At transverse order 16,
the largest normal-field difference from the 24/24 reference falls from
2.24e-5 to 3.37e-8 relative; the positive-density difference falls from
1.38e-6 to 2.04e-9. This is a targeted source-convergence result, not a
whole-sphere or dynamic acceptance certificate.

Use ``--source-longitude-order 24`` with ``potential_energy_quadrature.py``
to reproduce this control; all probe coordinates are in the report.
Only nonsingular longitude panels change. Duffy triangles, the physical
trial and the coefficient hash are unchanged. Tests independently check
high-harmonic recovery and quadrature moments.

Coefficient preparation is now outside repeated source and observation
evaluation. ``closed-local-k12-m32-prepared-coefficients.json`` replays the
same 256-longitude steady rings: relative changes are below 7.94e-16 for
E and 7.52e-16 for K. The 148-test and 99-test software checks are in
``energy-quadrature-refinement-tests.xml`` and
``energy-interface-regressions.xml``. The first includes a harmless JUnit
format warning about the test's recorded numerical properties.
``energy-current-regressions.xml`` adds 98 passing current, volume,
sheet, tube, ribbon and evolution tests, with the same JUnit-format
warning on tests that record numerical properties. These checks are
not a re-solved IGRF trajectory or complete-model acceptance.
``energy-longitude-sources.tar.gz`` contains and verifies the 81 launch
source hashes recorded by the longitude control. The only later change
in numerical evaluation requests gradients before scalar values so
Kompe reuses the Legendre table instead of computing it twice. It adds
no new cache; ``energy-shared-legendre-tests.xml`` checks that reuse,
both spherical poles, and the existing field identities.
``energy-refinement-final-tests.xml`` is the final combined check:
347 passes in 499.22 s, with recorded properties retained using JUnit's
legacy format and no format warnings. It does not certify the full
IGRF model or replace a matching energy assembly and dynamic re-solve.

``observation-norms-combined-bound-verified.json`` repeats the order-8/16,
256-longitude tail-norm calculation with the tighter Cauchy--Schwarz
upper bound. At order 16 the omitted-energy estimate lies between
3.16591e-6 and 7.67024e-6; the previous upper estimate was 1.85825e-5.
The new bound uses the same scalar/gradient norms, not a spectral decay
fit or a replacement energy matrix. Six checks in
``energy-tail-bound-tests.xml`` compare independent volume integrals
and reject negative squared-norm estimates. The norm-only driver also
no longer loads unused full work/energy/state arrays for a trial check.
The verified replay retains the exact original rows and explicitly
records the same coefficient hash as the source-integral control.
``energy-tail-bound-sources.tar.gz`` preserves the bound implementation.

The older dynamic-reference and surface-energy development sections
have moved verbatim from the current-status page to
``docs/source/igrf_validation_history.rst`` under "Energy development
record, through 2026-10-19". The current page retains the governing
forms, active results and unresolved checks; no evidence was removed.

What is not accepted
--------------------

The 2026-10-20 paired-source/interface work has not produced a new
accepted history. ``flux-conforming-hermite-source-control.json`` checks
interior derivatives and the one-sided sheet-current jump. The extra
``flux-conforming-hermite-edge-control.json`` checks inside the endpoint
extensions and rejects the candidate built from the old scalar table.
Do not infer current continuity from scalar continuity or from a jump
condition imposed by construction.

The source inverse-Laplacian now grades its Duffy radial coordinate for
off-chart near-footprint observations. ``endpoint_panels`` supplies the
geometric separation scales and is also reused by the full lower-Green
energy integration. Independent exact dipole/current and source-integral
tests cover this change. The slower rectangle-subdivision control was
stopped without writing a completed report after the efficient rule
was verified. ``duffy-graded-source-edge-control.json``
uses the same separation scales without repeatedly subdividing distant
longitude rectangles. They compare the SAME old trajectory and old
scalar samples with corrected fresh source integrals, not new dynamics.
``vertex-graded-source-edge-control.json`` additionally resolves the
linear/quadratic crossover on the coincident chart. The first cap
probe gives scaled defects 2.62e-6/2.68e-6 at orders 24/32; all probes
have completed. ``graded-source-implementation-2026-10-20.tar.gz``
preserves the implementation and its tests. The operator-table run
using only the first correction was stopped before producing a table;
regeneration restarted with both scales and bounded IGRF batches.

``joint-graded-paired-operators40-v128.json`` and its scalar table have
been regenerated at the existing 24 radial by 128 longitude source
grid, with source quadrature order 40. No old samples were reused.
The global interpolant failed; the piecewise source and interface
controls at the front of this record now pass at their stated scales.
After those controls,
``conforming_sources.py`` prepare work/moments from the original
component-source parent ``joint-surface-energy-q8-moments40.npz``.
``surface_energy.py --solve`` must then build its matching energy and
trajectory. No previous history's energy or ribbon certificate can be
transferred to these new sources.

None of the new steady spaces has matching, fully resolved magnetic
energy and a validated dynamic history. Full energy must include
lower-ball energy, the upper reflection, FAC self-energy and every cross
term. Then boundary Faraday, ribbons, volume/interface currents and
energy must be tested on that same re-solved trajectory.

A small linear residual, positive energy, or well-resolved selected
probe is not sufficient. Do not attach the older history's energy
certificate to new coefficients, discard weak modes, soften interfaces
or fit an electric correction to pass a diagnostic.

Historical controls
--------------------

The preceding README's detailed controls and commands are preserved,
verbatim, in ``HISTORY.rst`` under “Recent boundary and energy controls”.
Their use of “current” or “latest” is historical. The main formulation
and present limitations are in ``docs/source/igrf_validation.rst``.
