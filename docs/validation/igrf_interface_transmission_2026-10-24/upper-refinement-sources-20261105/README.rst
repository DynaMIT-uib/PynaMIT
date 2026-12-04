Original upper-work preparation and baseline ordering check
===========================================================

The first upper refinement assembled all 128 longitude work blocks
in 801 seconds, then stopped at the coefficient-wise baseline check.
No refined state or trajectory was accepted. The original sources are
preserved here, with hashes matching the preparation manifest:

* ``upper_refinement.py``:
  ``0c8d7087d028c93a2f64977c37274f45b66f57b4deeb449d7fa0b49deff30966``.
* ``steady_spatial_check.py``:
  ``febeccd1a9fbc72d73a8b635c099eaf8f381dab3c425e5f7e0827bbc50b38f56``.

The restricted solver had permuted the upper block to the front.
On the existing 5997-coordinate problem, reordering changed raw
coefficients by up to ``1.6589e-5``, but only ``4.1778e-9`` in the
relative boundary-dissipation norm. Both residuals were about
``2e-15``. Merely changing sequential diagonal scaling to division
by the outer product also changes coefficients at this level.
The comparison states are saved in
``../regional-closed-m28-upper-baseline-solver-check-20261105.npz``.

The active restricted solve now preserves equation order. With the
same original matrix and sequential scaling, it reproduces the saved
baseline coefficients exactly. The original baseline tolerance was
not relaxed. This removes an unnecessary numerical perturbation,
not a physical mode or a governing equation.

The optional ``--preparation-source`` continuation verifies the
original producer hash, unchanged numerical preparation syntax,
trial settings and dependencies before reusing these blocks. The
original manifest remains untouched and is included in the new
result's provenance. These snapshots are evidence, not active code.
