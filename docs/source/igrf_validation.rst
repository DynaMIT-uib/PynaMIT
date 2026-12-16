.. _igrf-validation:

Earlier induction checks with IGRF
===================================

This benchmark used the 2020 field and an earlier upper impedance.
It tested current conservation, magnetic work and the mapping of
electric fields by varying the magnetic and current representations.
A manufactured solution can verify the handling of a prescribed rate.
A separate test must recover that rate in a freely evolving solution.
The earlier loaded problem did not establish convergence of the
voltage around every field-line loop.

The `benchmark
<https://github.com/DynaMIT-uib/PynaMIT/blob/3ea5b86c84db0150c4c7098d9116600ec7757d09/docs/source/igrf_validation.rst>`_, `closed-current tests
<https://github.com/DynaMIT-uib/PynaMIT/blob/3ea5b86c84db0150c4c7098d9116600ec7757d09/docs/source/igrf_closed_current_validation.rst>`_ and
`verification history
<https://github.com/DynaMIT-uib/PynaMIT/blob/3ea5b86c84db0150c4c7098d9116600ec7757d09/docs/source/igrf_validation_history.rst>`_ record the equations,
resolution studies and remaining errors. Some records refer to
local data products that are unavailable in a fresh checkout.

For the separate field-line test see :ref:`igrf-inductive-mapping`.
For the present gap solver see :doc:`inductive_gap_model` and
:doc:`inductive_gap_status`. Results for one boundary law cannot
establish the accuracy of another.
