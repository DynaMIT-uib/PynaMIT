.. _gap-validation-contract:

Dipole pilot with a local impedance
====================================

This earlier study used a prescribed MAGE reference and a local
impedance on the outer sphere. It compared a prescribed normal
magnetic field with a responding one. The native replay tested
the forcing, discrete energy and time evolution. The unresolved
issue was the spatial accuracy of currents and voltages near the
boundary of the closed field lines. Refining time alone cannot
establish that accuracy.

Use :ref:`gap-spatial-convergence` for the original workflow and
its measured limitations. The `acceptance criteria
<https://github.com/DynaMIT-uib/PynaMIT/blob/3ea5b86c84db0150c4c7098d9116600ec7757d09/docs/source/gap_validation.rst>`_ and `development record
<https://github.com/DynaMIT-uib/PynaMIT/blob/3ea5b86c84db0150c4c7098d9116600ec7757d09/docs/source/gap_validation_history.rst>`_ describe the pilot. The raw
simulation files and the historical download targets are outside
this repository.

The common-current model has a different upper response.
See :doc:`inductive_gap_status` for its checks.
