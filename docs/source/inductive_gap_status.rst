.. _inductive-gap-status:

Inductive gap: status
=====================

*Updated 8 December 2026.*

* All work up to this date is preserved in commit ``dd01e034`` on branch
  ``wip/inductive-gap-2026-12-04``. Validation data stays on disk, outside
  Git.
* The model is :doc:`inductive_gap_model`, with the upper boundary in
  :doc:`upper_boundary`.
* The plan is ``docs/inductive_gap_review_and_plan_2026-12-04.md``.

Gates
-----

.. list-table::
   :header-rows: 1
   :widths: 24 16 60

   * - Gate
     - Status
     - Evidence and next step
   * - Model specification
     - Frozen 7 December (physics, linkage IVP, representation)
     - :doc:`inductive_gap_model`, :doc:`upper_boundary`; compact
       production statement in
       ``docs/inductive_gap_minimal_specification_2026-12-07.md``, reviewed
       in ``docs/inductive_gap_review_2026-12-07.md``. Implementation of the
       adopted upper boundary is pending.
   * - Upper-load representation
     - Chosen (dipole comparison)
     - Footprint pull-back with polynomials in the crossing cosine on each
       branch for production; constrained harmonics with one kink function
       per azimuthal order as the dipole cross-check. Plain harmonics are
       inadmissible (``experiments/gap/upper_load_dipole.py``;
       :doc:`upper_boundary`). On IGRF, conditioning and convergence must
       be re-established.
   * - Dipole reference, stage A (switches, jumps, trajectories)
     - V3, V4 (structural, :math:`m=1,2`) and V6 passed; general shielding
       accuracy limited by the slow grazing mode (production milestone)
     - Independent numpy implementations of the frozen model on a dipole,
       one azimuthal order at a time: ``experiments/gap/dipole_reference.py``
       (first version), ``dipole_reference_hp.py`` (graded caps),
       ``electric_dual.py`` (dual), ``grazing_observer_bound.py`` (certified
       brackets and observer bounds) and ``explicit_lift.py``. Details in
       the minimal specification, Appendices B.5–B.6. *Certified* means
       conforming spaces with every numerical control at least ten times
       below the quoted figure.

       * **Primal.** Graded caps on geometric meshes down to
         :math:`\tau_{\min}=0.35^{K-1}`; coarser spaces by exact
         restriction, so the energies rise exactly monotonically. Controls
         at :math:`K=10`:

         * quadrature :math:`2\times10^{-7}`;
         * harmonic truncation (:math:`l_{\max}` 160 against 200)
           :math:`2\times10^{-6}`;
         * roundoff :math:`3\times10^{-6}`.

         At :math:`K=11`–12 the near-null directions (thin bands next to the
         separatrix) are resolved only to :math:`5\times10^{-4}`, so those
         levels are not used for certification.
       * **V3** (:math:`m=0`): :math:`\cos^2\theta` to
         :math:`8\times10^{-10}`, sheet rate 923.02 A/s; without the
         half-sheets the graded caps recover the sheet as a limit. Cap drive
         :math:`8\times10^{-10}`.
       * **Dual.** :math:`\mathbf E=A\nabla L+B\nabla\varphi` on the dipole,
         :math:`H(\mathrm{curl})`-conforming. It combines the separable
         family, jump functions :math:`h\nabla L` (:math:`A` may jump across
         the separatrix) and bubbles :math:`b\nabla\varphi` vanishing on the
         separatrix (:math:`B` may kink). The bounds fall monotonically, and
         the electric :math:`L^2` norm changes by less than 3 %.
       * **Certified brackets** (real-field J s\ :sup:`-2`; primal
         :math:`K=10`; rate-norm bound in brackets):

         * :math:`m=1`, compatible: :math:`6.33453\times10^5\le U\le6.33955\times10^5`
           (0.079 %; 2.8 %);
         * :math:`m=2`, compatible: :math:`4.65963\times10^5\le U\le4.66194\times10^5`
           (0.050 %; 2.2 %);
         * incompatible: 31 % and 25 % (:math:`m=1`), 22 % and 18 %
           (:math:`m=2`).

       * **Grazing observer** (certified, mode-wise; minimal
         specification, B.6). For fixed :math:`m` the observer is bounded in
         the all-space energy norm: :math:`C_1=0.8764`,
         :math:`C_2=0.8415` V s J\ :sup:`-1/2` for complex amplitudes,
         :math:`\sqrt2` times that with real-field energies. The exact
         total trace at the grazing circle lies in [−17.9, 28.4] V
         (:math:`m=1`) and [−10.7, 18.1] V (:math:`m=2`) for the 1 kV
         compatible drives. For the incompatible drives the certified
         intervals (about ±800 V) carry no information.
       * **Observed convergence law** (not certified). For the tested
         graded spaces, energy and grazing trace both decay like
         :math:`1/(\log(1/\tau_{\min})+c_0)`, :math:`c_0\approx10.5`
         (:math:`m=1`) and 8.7 (:math:`m=2`).

         * The deficit equals :math:`\kappa C(f)^2/(\ell+c_0)` with one
           constant, :math:`\kappa=0.235` J s\ :sup:`-2` V\ :sup:`-2`, for
           every drive and every mixture tested. :math:`C(f)` is the
           grazing-trace amplitude.
         * The mixture with :math:`C=0` converges to
           :math:`2\times10^{-9}` at the third level, so the slow
           convergence is a single mode.
         * Extrapolated, the grazing trace is within a few volts of zero
           for every drive. These figures move by several volts with small
           data changes.

       * **External magnetic jumps** (``experiments/gap/external_jump.py``;
         minimal specification, B.7). The shielding response is the
         projection :math:`\Delta\mathbf b=-P_{\mathcal A}\mathbf h` of
         the external field onto the magnetic space, bracketed by an impulse
         dual that minimizes :math:`\tfrac12\|\mathbf h-\mathbf d\|^2`.

         * The axisymmetric reference
           (:math:`U^\ast=(R_I/R_M)^{2\ell+1}\tfrac12\|\mathbf h\|^2`) is
           exact to :math:`10^{-15}`.
         * Frozen flux at :math:`R_I` holds to :math:`3\times10^{-11}`;
           the dual's orthogonality to the equivalent-current fields to
           :math:`10^{-9}`; phase and amplitude invariance to
           :math:`2\times10^{-11}`.
         * Doubled shielding violates the bracket by a factor of 3–4.
         * Harmonics with :math:`\ell-m` odd give certified shielded
           energies to :math:`10^{-6}` or better. Harmonics that load the
           grazing observer have brackets of 19–24 %, because they excite
           the same slow mode as the switches, with the same constant 0.235
           and the same :math:`c_0`.

       * **Trajectories (V6)** (``experiments/gap/trajectory.py``; minimal
         specification, B.8). Full finite system: Pedersen–Hall
         ionospheric closure, tensor Alfvén load, characteristic, wind and
         external driving.

         * The energy identity holds to :math:`4\times10^{-13}` and the
           jump identity to :math:`10^{-15}`; linkage is continuous; the
           Hall term does no work.
         * Linkage integration equals direct integration with explicit
           shielding jumps to :math:`10^{-12}`, and the integrator
           converges at order 5. Held inputs are first order in the sample
           interval; linear interpolation of the inputs is second order
           (0.5 % at 4 s sampling, against 12 %).
         * Forming :math:`H^{-1}` explicitly stalls the raw-coordinate
           forms at :math:`10^{-3}`. In mass-matrix form (linear solves
           only) the raw coordinates are as accurate as energy-orthonormal
           ones at production-like resolution, so orthonormalization is not
           a production requirement (minimal specification, B.9).
         * On nested spaces, general forcing differs by 2.5–13 % between
           :math:`K=6` and 8; observer-free forcing agrees to
           :math:`10^{-13}`. The slow mode, not time integration, sets
           trajectory accuracy.

       * **What transfers to production** (``experiments/gap/production_checks.py``;
         minimal specification, B.9; review, seventh round).

         * Conditioning does not: the Jacobi-scaled condition number is
           :math:`3\times10^3`–:math:`3\times10^4` with one or two
           polynomial intervals per cap, against :math:`2\times10^{12}` at
           :math:`K=10`.
         * The slow mode does. Production-like spaces err by 2–7 % for
           compatible switches and observer-loading winds and by 41–53 %
           for external harmonics with :math:`\ell-m` even and incompatible
           switches; observer-free forcing is converged. Near the
           separatrix footprint the ionospheric current is not converged at
           any level reached.
         * Gram test: the increments of 13 independent forcings per order
           are rank one along the observer representer. Trajectories add one
           near-separatrix decay mode whose rate falls with every level.
           Enrichment with these two functions reproduces a fine level at
           production cost but cannot exceed it; not adopted.

       * **The separatrix layer is an interface artefact**
         (``experiments/gap/separatrix_layer.py``,
         ``experiments/gap/extended_reference.py``; minimal specification,
         B.10–B.13; review, eighth and ninth rounds).

         * It is forced by ideality at the curve where field lines touch
           :math:`R_M` while the exterior is frozen. A short connector
           (the near-grazing segments tied into one circuit) changes
           nothing; it is absent for :math:`m=0`; steady states converge to
           1.5 % at one interval per cap. It moves with :math:`R_M`.
         * Away from the footprint, refining changes steady,
           current-driven, wind-driven and :math:`m=0` responses by
           1.5–10 %, and inductive responses to :math:`m\ge1` external field
           changes by up to 74 % in :math:`E` for isolated external fields
           (B.13). These are resolution differences, not modelling-error
           bounds.
         * Extended-domain reference (boundary at 2.5 :math:`R_E`, external
           jump, B.12): with jointly constructed exterior data the coarse
           levels agree to 0.1–2 % in :math:`E` away from both footprints;
           without the exterior potential impulse, 20–120 %. The extension
           of data rule 4 to the total exterior field is withdrawn (B.11):
           rule 4 applies to the background only.
         * Decision: keep the formulation at one interval per cap (stated
           as part of the approximation), pass transient exterior data
           jointly and unchanged (data rule 5), and document the
           limitation.

       * **Direct checks passed** (B.14): pointwise orthogonality of the
         jump dual to the field-aligned basis fields (at most 3e-6
         relative), and V5 line and loop voltages for switches and jumps.

       * **Consequences.** The dual is the sharp reference at grazing. A
         magnetic energy that creeps up almost linearly in
         :math:`\log(1/h)` is not evidence of divergence; the dual bound
         decides. Compatible data shrink the primal's grazing error by
         about 1000 in energy (data rule 4 in :doc:`upper_boundary`). The
         slow convergence is one mode of the magnetic space per azimuthal
         order, for switches and jumps alike.
   * - Grazing checks
     - Unit and local checks passed
     - Observer unit tests in four harmonic bases and two radii (error
       1e-14); both local controls of the minimal specification, including
       the exact strip norms and the discrete label-space test
       (``experiments/gap/grazing_checks.py``). Next: the total-trace
       observer on the actual operators, :math:`m=1,2`.
   * - Steady mapping
     - Passed with the previous upper law; to repeat
     - Maximum defect 0.71 µV over 30 fixed ribbons (2.84e-8 of the path
       voltage), checked against an independent field-line-constant
       potential. The steady problem changes with the adopted boundary, so
       this must be re-run.
   * - Switch test
     - Not passed; superseded
     - With the previous upper law and reduced trial spaces: 8.5–11 mV
       RMS on 32 held-out 250 km loops, against poloidal and toroidal
       contributions of about 4.26 V each (0.2 %). The reduced spaces left
       58–93 % of each loop's field unrepresented. Next: run the test for
       the adopted boundary in full nested native spaces, starting from the
       exact axisymmetric dipole reference (below). Whether the archived
       switch drives met the grazing admissibility condition was not
       checked.
   * - Dipole calibration and separatrix test
     - Not started; separatrix question answered for the rate
     - **First next step.** Run the IGRF code path on a dipole with the
       adopted boundary. The exact axisymmetric switch shows that the
       instantaneous rate has a separatrix sheet whenever the drive is
       curved at the grazing circle, so the sheet amplitudes stay in the
       state.
   * - Electric (dual) solve
     - Numerical dual on the dipole for :math:`m=1,2`
     - Written for the adopted boundary (:doc:`inductive_gap_model`,
       "Electric (dual) solve"). Exact closed form for an axisymmetric
       drive on a dipole, checked two ways to 1e-11. The :math:`m=1,2` duals
       with separatrix jumps and bubbles
       (``experiments/gap/electric_dual.py``) come within :math:`10^{-5}` of
       the primal extrapolation for the compatible drives (stage A above).
       Next: the external-jump dual.
   * - IGRF nested native ladder
     - Not started
     - Rebuild :math:`H` in the full native space with the corrected
       field, at three nested resolutions.
   * - Dynamic trajectory
     - Paused
     - The previous law's reduced-time-basis run had a worst ribbon defect
       of 62.8 mV at :math:`t=0` and 0.13 mV at 20 s. Resume after the
       switch test passes.
   * - Validity diagnostics
     - One-dimensional estimate done
     - The inductive gap improves on electrostatic mapping where intended:
       closed lines by day, and waves arriving from MAGE (below). Next:
       maps of the per-line ratios on IGRF, with day and night density
       models and MAGE's Alfvén speed.
   * - Production path (D5)
     - Audited; actions pending
     - All 11 changed regression baselines are interhemispherically
       coupled runs; the uncoupled tests are unchanged. Actions need native
       test runs (see below).
   * - Validation data
     - First pass done
     - 133.5 GB removed (``docs/validation/deleted_2026-12-04.tsv.gz``);
       all doc links verified. The deeper cut follows the archiving of the
       old records.

Validity estimate: one field line
---------------------------------

*4 December 2026.* ``experiments/gap/transmission_line.py``; results in
``experiments/gap/results/transmission_line_2026-12-04.json``.

**Method.** One flux tube is a transmission line: inductance
:math:`\mu_0` per unit length and capacitance :math:`1/(\mu_0v_A^2)`
(the plasma inertia the model neglects). It is driven by an EMF behind one
termination and loaded by the other. Three descriptions are compared:

* electrostatic mapping (a perfect connector);
* the inductive gap (a series inductance :math:`\mu_0\ell`);
* the cold-plasma line with an Alfvén-speed profile, as reference.

Two currents are compared:

* **Driven end.** For a closed line, the hemisphere with the source. For an
  upper-connected line, the ionosphere when the source is there (winds).
* **Far end.** For a closed line, the conjugate hemisphere. For an
  upper-connected line, by reciprocity, the ionosphere when the wave
  arrives from MAGE.

The model's per-line ratios (:doc:`inductive_gap_model`, "Validity
diagnostics") are :math:`\epsilon_{\rm drive}` and :math:`\epsilon_{\rm far}`;
:math:`\tau_L` is the inductive time.

**Assumptions.**

* dipole field lines from :math:`R_I=6500` km;
* uniform tube cross-section;
* an O\ :sup:`+` Chapman layer plus plasmaspheric H\ :sup:`+`, by day
  (peak :math:`10^{12}` m\ :sup:`-3`) and by night
  (:math:`2\times10^{11}` m\ :sup:`-3`);
* an upper load at :math:`R_M` of :math:`\mu_0v_A`, with :math:`v_A=1000`
  km/s or the local value.

These are estimates, not MAGE or IGRF results.

**Verification.**

* Line solver against the analytic uniform line: :math:`7\times10^{-8}`.
* Time-domain step response against the exact sum of reflections: 0.2 %.

.. list-table:: Periods above which the inductive gap beats electrostatic
   mapping, and above which its current error is below 10 % (electrostatic
   mapping's 10 % period in brackets).
   :header-rows: 1
   :widths: 30 9 15 23 23

   * - Field line
     - :math:`\tau_L`
     - :math:`\epsilon_{\rm drive}` / :math:`\epsilon_{\rm far}`
     - Driven end
     - Far end
   * - Closed, L=1.3, night, 1 S
     - 5.3 s
     - 0.51 / 0.51
     - never; 178 s (168 s)
     - 5 s; 178 s (531 s)
   * - Closed, L=1.3, day, 5 S
     - 27 s
     - 0.09 / 0.09
     - 30 s; 211 s (>1000 s)
     - 5 s; 211 s (>1000 s)
   * - Closed, L=1.3, day, 10 S
     - 53 s
     - 0.02 / 0.02
     - 21 s; 211 s (>1000 s)
     - 6 s; 141 s (>1000 s)
   * - Closed, L=1.15, day, 5 S
     - 16 s
     - 0.27 / 0.27
     - 50 s; 282 s (794 s)
     - 17 s; 299 s (>1000 s)
   * - Closed, L=1.45, day, 5 S
     - 36 s
     - 0.05 / 0.05
     - 25 s; 211 s (>1000 s)
     - 5 s; 188 s (>1000 s)
   * - Upper, L=3, night, 1 S, 1000 km/s
     - 1.9 s
     - 0.38 / 0.31
     - 17 s; 53 s (75 s)
     - 1 s; 40 s (158 s)
   * - Upper, L=3, day, 10 S, 1000 km/s
     - 3.1 s
     - 1.7 / 0.14
     - never; 335 s (150 s)
     - 3 s; 33 s (224 s)
   * - Upper, L=3, day, 10 S, local :math:`v_A`
     - 0.7 s
     - 34 / 0.61
     - never; >1000 s (>1000 s)
     - 4 s; 35 s (75 s)

**Findings.** All 21 cases are in the results file.

* **Closed lines by day** (:math:`\Sigma_P=5`–10 S). The inductive time is
  16–72 s. Electrostatic mapping is therefore off by more than 10 % up to
  periods of 13 min, and in most cases beyond 1000 s. The inductive gap
  brings the error below 10 % above 2–5 min and beats electrostatic
  mapping above 5–50 s.
* **Near the closed-line resonance** (60–70 s by day with this density
  model), both descriptions fail.
* **Closed lines at night** (1 S). The inductive time is 3–7 s and
  :math:`\epsilon=0.3`–1.5. In the driven hemisphere the inductive gap
  helps only where :math:`\epsilon<1/2` (L=1.45 here). Both descriptions
  are within 10 % above about 1.5–5 min. In the conjugate hemisphere the
  inductive gap is better.
* **Waves arriving from MAGE.** On upper-connected lines the inductive gap
  is within 10 % above 30–70 s and beats electrostatic mapping above a few
  seconds. Electrostatic mapping needs 70–250 s.
* **Ionospheric drives on upper-connected lines.** The F-region inertia, in
  parallel with the weak Alfvén load at :math:`R_M`, dominates
  (:math:`\epsilon_{\rm drive}=0.3`–37). The inductive gap helps only
  where :math:`\epsilon_{\rm drive}<1/2` (night, 1000 km/s load). By day
  neither description is accurate below about 2 min.

The inductive gap is therefore a controlled improvement where it is meant
to act: interhemispheric coupling on closed lines by day, and currents
driven from MAGE. The per-line ratios mark where it is not.

.. figure:: figures/transmission_line_validity.svg
   :width: 100%

   Left and centre: current errors against period, for the two ends of a
   closed and an upper-connected line. Right: the driven-hemisphere current
   after a step EMF on the closed line.

Dipole pilot: parked
--------------------

The axisymmetric-dipole pilot (one m=6 sector, two loads) is parked, not
accepted.

* **Passed:**

  * P1, equations and benchmarks;
  * P5, observable convergence: worst combined change 0.089 % against a
    0.5 % budget;
  * P6, restart.

* **Partial:**

  * P2, boundary and volume equations;
  * P3, separatrix and footprints;
  * P4, independent energy;
  * P7, reproducibility record.

It used the previous upper law. Its open interface and energy questions
are better answered by the dipole calibration and the dual solve under the
adopted boundary. The record is :doc:`gap_validation`.

Next actions (need the native ``pynamit-new`` environment)
----------------------------------------------------------

Run with one BLAS/OpenMP thread per process, and parallelize across
processes. Concurrent multi-threaded OpenBLAS calls corrupted results in
this environment.

1. **Production path (D5).**

   * Compare HEAD ``1abf305f`` with this branch on the 11 changed and 4
     uncoupled regression tests.
   * Then keep the IGRF base-vector fix (with an orthogonality test).
   * Revert the Q_eff wind-fit change, or make it opt-in.
   * Restore the regularized radial-current weighting.
   * Make the coupling settings explicit.
   * Restore the published coupled formulation as the default. Keep the
     new formulation selectable until it is shown to be more accurate.

2. **Implement the frozen model** in one consolidated ``experiments/gap``
   package, dipole first, one azimuthal mode at a time. Use the
   representation of :doc:`inductive_gap_model` ("Representation"):

   * FAC amplitudes on the footprint domains (closed band, two caps) with
     separatrix sheet functions, through the existing field-line mapping;
   * fields, :math:`H` and :math:`F` with the existing spherical-harmonic
     operators and the decaying continuation above :math:`R_M`;
   * the Gauss split and storage;
   * the Alfvén load pulled back to the footprint caps, and :math:`R_A`;
   * linkage time integration with the incoming datum :math:`g_M`.

3. **Verify in this order** (``docs/inductive_gap_review_2026-12-07.md``,
   V1–V7):

   * V1 unit checks: Gauss round trip, Poynting identity by independent
     quadrature, the external-field weight;
   * V2 the production load reproduces the local-control numbers, and on
     the dipole agrees with constrained harmonics plus one kink function;
   * V3 the exact axisymmetric switch
     (``experiments/gap/axisymmetric_switch.py``): first a cap away from
     the grazing circle (no sheet), then :math:`\cos^2\theta` (sheet
     required). Primal energies must rise monotonically to the reference;
   * V4 (revised and approved 8 December;
     ``docs/inductive_gap_review_2026-12-07.md``) :math:`m=1,2` switches
     and external jumps:

     * a certified bracket of at most 0.2 % for compatible analytical
       drives, with the rate-norm bound;
     * finite dual bounds and reported gaps for incompatible stress tests;
     * nested primal and dual convergence, with no prescribed law;
     * mode-wise certified grazing-observer bounds and near-grazing trace
       comparisons;
     * bounded electric :math:`L^2` norms and
       :math:`H(\mathrm{curl})`-conforming duals;
     * external jumps verified independently, including the integrated
       impulse;
     * separate quadrature, conditioning and truncation controls, with
       extrapolation reported apart.

     The switch and external-jump items are met structurally on the dipole
     reference. High-accuracy general shielding remains a production
     milestone, limited by the separatrix layer. The layer is an interface
     artefact (B.10), not a physical current, so it is documented as a
     limitation rather than resolved: production uses one interval per cap
     (part of the approximation), applies data rule 4 to the background
     only and passes transient exterior data jointly (data rule 5);
   * V5 loop voltages (passed on the dipole reference, B.14; repeat on
     IGRF);
   * V6 trajectories (passed on the dipole reference; linear solves in
     mass-matrix form, inputs interpolated linearly);
   * V7 IGRF, re-establishing the footprint load's conditioning and
     convergence there, under the acceptance contract in
     :doc:`inductive_gap_model`. Checklist:

     * point fields of the traced basis currents reproduce :math:`H` by
       volume quadrature (as ``experiments/gap/primal_fields.py``);
     * V5 on IGRF lines: closed-line integrals of
       :math:`\hat{\mathbf b}\cdot\Delta\mathbf A` vanish, upper-line ones
       equal the switch potential at the crossing, jump integrals vanish;
     * pointwise orthogonality of the jump dual to the field-aligned basis
       fields;
     * the grazing observer on the oblique IGRF grazing curve; data rule 4
       for the background, with its diagnostics;
     * production at one interval per cap, plus one refined level for
       inductive :math:`m\ge1` responses, reported as a sensitivity, not an
       error bound;
     * a synthetic rapid ramp with jointly constructed data, interval
       averaged against point-sampled potential (data rule 5).

Records
-------

The dated laboratory records are kept unchanged in the archive section of
this documentation:

* :doc:`gap_validation`, with its history;
* :doc:`igrf_validation`, with its plan, controls, history, implementation
  guide and closed-current record;
* :doc:`boundary_response`;
* :doc:`exterior_closure`.

They document the path to the adopted model and the evidence behind the
numbers above. They do not define the current model.
