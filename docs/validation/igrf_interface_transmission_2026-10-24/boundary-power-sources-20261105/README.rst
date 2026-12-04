Historical source snapshot: existing boundary-power calculation
===============================================================

These four files were copied before centralizing the upper potential
basis definition on 5 November 2026. They are evidence, not active
modules; do not add this directory to the Python import path.

The already-running boundary-power process (PID 98255, runner 80748)
had loaded the original boundary evaluation code. Its input is
``regional-closed-m28-dynamic-relative-current-l96.npz``, SHA256
``14d4f4b00121932116bea05565ad16c1eb725ff11bf122da30431011e29f2b1c``.
Neither that history, its reference state, its geometry nor its work
rules were changed. Updating source files on disk does not replace
the Python functions already loaded into that process.

The original ``steady_geometry.py`` has SHA256
``7948894b60d9fa01084da4dfff37aedd9ec46f0327eae20b7f0035a50b0b9753``.
The boundary-power report records its direct evaluator but not this
transitive dependency; this snapshot preserves that implementation.
The other files preserve the prior energy/projection definitions.

Historical trials use SH degree 16 and interface longitude degree 12.
The active code interprets that old file format at one boundary and
records both degrees explicitly in enlarged trials. No old numerical
artifact is reinterpreted as an enlarged trial. The old power result
will concern only its original trajectory, not the new steady controls
or any future enlarged-space dynamic solve.
