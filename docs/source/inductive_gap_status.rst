.. _inductive-gap-status:

Inductive gap: status
=====================

*Updated 7 December 2026.*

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
   * - Dipole reference, stage A (switch rate)
     - V3 passed; level (a) shown for :math:`m=1`; B.1 open
     - ``experiments/gap/dipole_reference.py``, an independent numpy
       implementation of the frozen model, one azimuthal order at a time.

       * :math:`m=0` exact references: the :math:`\cos^2\theta` drive
         to :math:`8\times10^{-10}` in energy, with sheet rate 922.96 A/s
         against 923.02; the cap drive to :math:`6\times10^{-7}`.
       * :math:`m=1,2`, compatible drives: energies converge (cap away
         from grazing to :math:`10^{-6}`). The total trace at the grazing
         circle falls only slowly with refinement: from 0.19 to 0.16 of
         its scale for :math:`m=1` and from 0.06 to 0.03 for :math:`m=2`.
       * :math:`m=1,2`, zero-mean incompatible drive: the energy still
         grows by about 5 % per e-fold of resolution.
       * **Explicit electric lift** (``experiments/gap/explicit_lift.py``).
         The construction proposed in review is admissible: ideal to
         :math:`10^{-16}`, with the required traces, and regular at the
         equator and the poles. It gives rigorous upper bounds, so
         zero-mean incompatible :math:`m=1` drives have finite
         instantaneous energy (admissibility level (a), for these drives).
       * **Bracket** (real-field energies, J s\ :sup:`-2`; primal at cap
         degree 64, optimized separable dual):

         * compatible, curved: :math:`6.334\times10^5\le U\le6.434\times10^5` (1.6 %);
         * incompatible, symmetric: :math:`1.444\times10^6\le U\le2.135\times10^6`;
         * incompatible, asymmetric: :math:`1.828\times10^6\le U\le2.528\times10^6`.

         No primal energy exceeds a dual bound.
       * **The primal is the weak side next to the rim** for
         :math:`m\ge1`. Adding singular cap functions
         (:math:`\log\tau/\tau`, :math:`\tau^{\pm1/2}`) raises the
         incompatible primal energy by about 40 % towards the bound, at
         the cost of conditioning.
       * **Trace near grazing.** For the incompatible drives the residual
         is a broad offset that shrinks slowly, so the global poloidal
         response is under-resolved. For the compatible drive the profile
         has converged, but about 2 % of its scale remains on the equator
         and decreases slowly. The pointwise trace converges much more
         slowly than the energy.
       * The prediction that compatible data meet the grazing condition by
         themselves stays open. Next: a cap basis graded geometrically
         towards the rim (local, well conditioned), and a dual with
         separatrix-jump functions, aiming at a bracket below 1 %.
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
     - Specified; exact in one case
     - Written for the adopted boundary (:doc:`inductive_gap_model`,
       "Electric (dual) solve"). Exact closed form for an axisymmetric
       drive on a dipole, checked two ways to 1e-11. Next: the numerical
       dual on the dipole, one azimuthal mode at a time.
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
   * V4 :math:`m=1,2` switches and external jumps, with the total-trace
     grazing observer and the dual. Establish the dual's completeness on
     the V3 references first;
   * V5 loop voltages within their bounds;
   * V6 trajectories;
   * V7 IGRF, re-establishing the footprint load's conditioning and
     convergence there, under the acceptance contract in
     :doc:`inductive_gap_model`.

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
