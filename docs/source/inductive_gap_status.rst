.. _inductive-gap-status:

Inductive gap: status
=====================

*Updated 4 December 2026.*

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
     - Adopted
     - :doc:`inductive_gap_model`, :doc:`upper_boundary`. Implementation
       of the adopted upper boundary is pending.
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
       58–93 % of each loop's field unrepresented. Next: redefine the test
       for the adopted boundary and run it in full nested native spaces.
   * - Dipole calibration and separatrix test
     - Not started
     - **First next step.** Run the IGRF code path on a dipole with the
       adopted boundary. Test whether separatrix sheets are still needed.
   * - Electric (dual) solve
     - Not started
     - Write it down for the adopted boundary; verify on the dipole first.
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
     - Not computed
     - Compute :math:`\epsilon_{\rm gap}=W_E/W_B` on the steady IGRF
       solution, with day and night density models.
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

2. **Implement the adopted upper boundary** in one consolidated
   ``experiments/gap`` package:

   * the Gauss split and storage;
   * the Alfvén conductance tensor and :math:`R_A`;
   * the pre-shielded external field.

   Then pass verification checks 1–4 and 7 of :doc:`upper_boundary`.

3. **Dipole calibration and separatrix test** (plan, Phase 3).
4. **Dual solve** (plan, Phase 4).
5. **IGRF nested native ladder** (plan, Phase 5), under the acceptance
   contract in :doc:`inductive_gap_model`.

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
