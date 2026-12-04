Validation experiments and evidence
===================================

For the selected IGRF formulation and its acceptance status, start with
``docs/source/igrf_validation.rst``. For the active calculation, source
responsibilities, artifacts and independent checks, read
``igrf_interface_transmission_2026-10-24/README.rst``.

The ordinary researcher workflow remains in ``src/pynamit``. These
experimental drivers and their partially validated models are not an
alternative public simulation API.

Dated directories preserve scientific evidence, including failed trials
and superseded trajectories. Some also contain numerical routines still
imported by the active calculation; dates alone do not determine whether
a module is obsolete. Do not move or remove them during a running solve.

Each result belongs to its named inputs, representation and code hashes.
An older energy or boundary check does not validate a replacement state.
Keep source snapshots, manifests, partial checkpoints and reports together.
The active directory's ``HISTORY.rst``, dated ``overview_*.rst`` and
``implementation_*.rst`` snapshots, and the published IGRF development
record hold the historical narrative. The current README indexes them;
new status belongs in the current overview, not among old statements
that an experiment is "running".
