.. _igrf-validation-controls:

IGRF controls and historical records
====================================

The detailed laboratory notes are preserved separately from the current
formulation and workflow. They retain their original experimental order,
failed trials, numerical values and reproduction commands. Statements
such as "current", "running" and "complete" refer to the individual
experiment, not today's acceptance status.

* :download:`Numerical review snapshot, 2026-11-12 <../validation/igrf_interface_transmission_2026-10-24/overview_2026-11-12T1645.rst>`:
  the detailed coupled steady, source-inverse, upper-factor and alternate
  representation controls before shortening the current overview.
  It preserves negative and inconclusive results as well as verified fixes.

* :download:`Later work-attribution drivers, 2026-11-12 <../validation/igrf_interface_transmission_2026-10-24/upper-work-attribution-drivers-20261112T1720.tar.gz>`
  and :download:`endpoint and direction controls <../validation/igrf_interface_transmission_2026-10-24/upper-endpoint-controls-20261112T1730.tar.gz>`:
  exact executed drivers for the completed native-block, alternative-space,
  split-quadrature and background-direction comparisons. Their numerical
  results are the matching dated JSON/NPZ reports, not accepted new states.

* :download:`Overview snapshot, 2026-11-10 <../validation/igrf_interface_transmission_2026-10-24/overview_2026-11-10.rst>`:
  the complete 4519-line record before separating current equations and
  evidence from chronological experiments. It preserves the coupled
  potential/FAC, work-integration and magnetic-energy investigations.

* :download:`Interface-transmission laboratory record, through 2026-10-28 <../validation/igrf_interface_transmission_2026-10-24/HISTORY.rst>`:
  the former 3992-line audit README, preserved verbatim beneath an archive
  notice. This is the detailed source, work, interface and energy record.
* :download:`Former public overview, frozen 2026-10-28 <../validation/igrf_interface_transmission_2026-10-24/overview_2026-10-28.rst>`:
  a verbatim snapshot for provenance, not a second current status page.
* :ref:`igrf-validation-history`: the earlier published development record,
  including the derivations, rejected representations and older histories.
* :download:`Public overview snapshot, 2026-11-04 <../validation/igrf_interface_transmission_2026-10-24/overview_2026-11-04.rst>`
  and :download:`Implementation snapshot, 2026-11-04 <../validation/igrf_interface_transmission_2026-10-24/implementation_2026-11-04.rst>`:
  the subsequent potential/current quadrature investigations, failed and
  completed trajectories, near-contact controls and worker benchmarks.
  The original page text is unchanged beneath each snapshot notice.

Finding the relevant control
----------------------------

The later :download:`Implementation record, frozen 2026-11-07 <../validation/igrf_interface_transmission_2026-10-24/implementation_2026-11-07.rst>`
retains the completed relative-current runs, split-ribbon controls and
nested re-solves. The :download:`pre-cleanup source archive <../validation/igrf_interface_transmission_2026-10-24/implementation-before-cleanup-20261107.tar.gz>`
preserves their experimental code and tests, including the removed
weak-report CLI adapter. These are reproducibility records, not current
acceptance claims.

The :download:`pre-library-extraction archive <../validation/igrf_interface_transmission_2026-10-24/implementation-before-library-cleanup-20261107.tar.gz>`
preserves the next cleanup boundary: shared functions now live in
``experiments/igrf``. It also preserves the two removed probe commands
that reconstructed incompatible scalar-source conventions. Restore
archived implementations separately when replaying old checkpoints;
current source signatures must not be substituted into old manifests.

Within the interface-transmission record:

* **Energy accuracy:** start with the complete-term energy, current-source
  coordinates and mixed-field band sections. Their companion report is
  ``mixed-sensitive-l32-l64-l96-controls.json``. Distinguish fixed probe
  refinements from all-space or trajectory acceptance.
* **Steady Faraday:** the physical finite-patch and matched spatial
  refinement sections retain the fixed-current controls. The later
  coupled-patch section describes the diagnostic prepared for the new
  solve; it does not report a completed coupled trajectory.
* **Interface and quadrature failures:** the source-coincidence, polar
  metric, direct-source and interface-balance sections record what failed,
  what changed and what each correction did not explain.
* **Reproduction:** named JSON reports, executed-source snapshots and
  checkpoint manifests remain alongside their results in the dated audit
  directories. Old commands reproduce their own trials, not the current
  calculation. Its identity comes from the saved fields and hashes, not
  an old coordinate count, command or filename.

Return to :ref:`igrf-validation` for current status and
:ref:`igrf-validation-implementation` for the active implementation.
