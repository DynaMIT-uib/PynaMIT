Rejected broad-refinement coordinates
=====================================

This preparation completed its Hodge and current-work integrations,
but the symmetric work matrix failed Cholesky at leading minor 7340,
inside the lower-potential block. No steady state was accepted or
written. Preserve these matrices as diagnostic evidence, not as a
validated evolution or equilibrium.

The sequential spline-coordinate map has condition number
1.76619622858942e13 on the 46-dimensional refined radial space,
compared with 1280.7395 before the broad refinement. Its smallest
singular value is 1.4671870994e-13. This exposes nearly dependent
coordinates before any current mapping or physical work integration.

The replacement retains the identical old functions and fine mesh.
Pivoted QR of the exact old-space coefficient embedding selects
complementary fine B-splines; it neither drops directions nor fits a
field. The resulting complete coefficient map has condition number
1283.7932. The reproducible regression is
``test_broad_closed_refinement_is_complete_and_well_conditioned``.

The fresh assembly is ``closed-p15-potential-broad-stable-20261110``.
It does not transform these rounded work blocks through the unstable
coordinate change. The original inputs and preparation hashes remain
in ``inputs.json``; subsequent source revisions must not be mistaken
for the source version used by this rejected preparation.
