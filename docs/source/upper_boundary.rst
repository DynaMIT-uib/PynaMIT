.. _upper-boundary:

Earlier magnetospheric boundaries
=================================

The present model uses the same upper current in the conductance
law and in the magnetic field. See :doc:`inductive_gap_model` and
:doc:`inductive_gap_numerics`.

Two earlier approximations appear in the validation record.

* The local impedance in :doc:`boundary_response` was used in the
  dipole and IGRF pilot studies. Their verification results apply to
  those experiments.
* A later model used a curl-free magnetic return with a separate
  condition on the upper flux linkage. Applying that extra condition
  to the common-current model would change the boundary problem.

The archived `model equations
<https://github.com/DynaMIT-uib/PynaMIT/blob/3ea5b86c84db0150c4c7098d9116600ec7757d09/docs/source/inductive_gap_model.rst>`_
and `upper boundary derivation
<https://github.com/DynaMIT-uib/PynaMIT/blob/3ea5b86c84db0150c4c7098d9116600ec7757d09/docs/source/upper_boundary.rst>`_
give the assumptions of that second formulation. The earlier
`research plans
<https://github.com/DynaMIT-uib/PynaMIT/tree/3ea5b86c84db0150c4c7098d9116600ec7757d09/docs>`_
are preserved with their original code.
