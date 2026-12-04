Interpretation of this control
==============================

The ``steady``, ``D`` and ``f`` arrays are complete re-solves of the
original upper-only forcing with corrected logarithmic source quadrature.
They are the inputs to ``lower-log-product-ribbons-20261109``.

Do NOT interpret the ``manufactured_states`` or recovery-error fields
in this particular directory as errors against an independent physical
target. Its supplied manufactured forcing was constructed with the old
finite inverse, which is precisely what changed. Those fields measure
disagreement with that historical numerical forcing. Independent recovery
is instead tested by ``lower-log-product-20261109`` using Green forcing.
The driver now requires an independent Green source when manufactured
forcing is requested, and supports original-forcing-only controls without
that additional input. No original-forcing state here is altered.
